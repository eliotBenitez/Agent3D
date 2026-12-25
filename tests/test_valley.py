import json
import math
import tempfile
import unittest
from pathlib import Path

from agent3d import DEMOS, sha
from agent3d.glb_tools import read_accessor, read_glb
from agent3d.solid import compile_doc
from examples.valley import DURATION, build


class ValleyTests(unittest.TestCase):
    root = DEMOS / "valley"

    @classmethod
    def setUpClass(cls):
        cls.first = json.loads((cls.root / "assembly.json").read_text())[0]

    def test_generator_and_all_landscape_assets_match_demo(self):
        with tempfile.TemporaryDirectory() as td:
            spec = build(Path(td))
            self.assertEqual(self.first["spec"], spec)
            self.assertEqual(set(compile_doc(spec)), set(self.first["geometry"]))
            for asset in spec["imports"].values():
                self.assertEqual(sha(self.root / asset["file"]), asset["sha256"])
        self.assertEqual(sha(self.root / self.first["file"]), self.first["sha256"])

    def test_valley_loop(self):
        gltf, raw = read_glb(self.root / self.first["file"])
        (clip,) = gltf["animations"]
        self.assertEqual(clip["name"], "valley")
        moving = set()
        for channel in clip["channels"]:
            sampler = clip["samplers"][channel["sampler"]]
            target = channel["target"]
            name = gltf["nodes"][target["node"]]["name"]
            times = read_accessor(gltf, raw, sampler["input"])
            values = read_accessor(gltf, raw, sampler["output"])
            self.assertEqual((times[0], times[-1]), (0, DURATION))
            signs = (-1, 1) if target["path"] == "rotation" else (1,)
            self.assertLess(
                min(math.dist(values[0], [s * v for v in values[-1]]) for s in signs), 1e-4, name
            )
            if any(math.dist(values[0], v) > 0.1 for v in values):
                moving.add(name)
        self.assertTrue({"p_rotor_sail0_spar", "p_boat_hull", "p_birds_bird1_1"} <= moving)
