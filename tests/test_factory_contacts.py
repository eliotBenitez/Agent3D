import importlib.util
import json
import math
import unittest

from agent3d import DEMOS, sha
from agent3d.animate import validate_keys
from agent3d.glb_tools import read_accessor, read_glb
from agent3d.solid import make_resolvers


class ContactRevisionTests(unittest.TestCase):
    def test_linear_tracks_can_include_the_loop_endpoint(self):
        num, vec = make_resolvers({})
        keys = [[i / 24, i] for i in range(481)]
        validate_keys({"keys": keys, "ease": "linear"}, num, vec)
        with self.assertRaisesRegex(ValueError, "481"):
            validate_keys({"keys": keys + [[21, 0]], "ease": "linear"}, num, vec)
        with self.assertRaisesRegex(ValueError, "64"):
            validate_keys({"keys": keys}, num, vec)

    def test_baked_clip_is_complete_without_the_solver(self):
        root = DEMOS / "factory"
        entry = json.loads((root / "assembly.json").read_text())[1]
        self.assertEqual(entry["sha256"], sha(root / entry["file"]))
        gltf, data = read_glb(root / entry["file"])
        (clip,) = gltf["animations"]
        self.assertEqual(clip["name"], "contacts")
        targets = set()
        for channel in clip["channels"]:
            target = channel["target"]
            name = gltf["nodes"][target["node"]]["name"]
            targets.add((name, target["path"]))
            sampler = clip["samplers"][channel["sampler"]]
            times = read_accessor(gltf, data, sampler["input"])
            values = read_accessor(gltf, data, sampler["output"])
            self.assertEqual((times[0], times[-1]), (0, 20))
            signs = (-1, 1) if target["path"] == "rotation" else (1,)
            self.assertLess(
                min(math.dist(values[0], [s * x for x in values[-1]]) for s in signs), 1e-4, name
            )
        for part in ("bot_shell", "bot_head", "bot_sole_0", "bot_sole_1", "bot_socket"):
            self.assertIn(("p_" + part, "rotation"), targets)
        self.assertIn(("p_line_pallet", "translation"), targets)


@unittest.skipUnless(
    importlib.util.find_spec("mujoco"), "Install the contacts extra to rerun dynamics"
)
class FactoryDynamicsTests(unittest.TestCase):
    def test_load_transfer_and_contact_latches(self):
        from examples.factory_contacts import bake, prepare, simulate

        doc = prepare()
        frames, report = simulate(doc)
        self.assertTrue(report["passed"])
        self.assertLess(report["max_penetration_mm"], 1)
        self.assertEqual(report["steps"], 10800)
        self.assertEqual(len(frames), 451)
        self.assertTrue(7.7 < report["events"]["neck_lock"] < 8.3)
        self.assertTrue(11 < report["events"]["socket_lock"] < 11.6)
        loads = report["frame_peak_N"]
        self.assertGreater(loads[3 * 24]["ear0+left"], 0)
        self.assertNotIn("ear0+left", loads[6 * 24])
        for leg in (0, 1):
            self.assertGreater(loads[16 * 24][f"shuttle+sole{leg}"], 0)
            self.assertNotIn(f"pallet+sole{leg}", loads[16 * 24])
        # Ensure baking actually replaces the old trajectory, including accumulated slip.
        keys = bake(doc, frames)["objects"]["bot_shell"]["animate"]["move"]["keys"]
        end = next(p for t, p in keys if t == 18.75)
        self.assertLess(math.dist(end, frames[-1]["robot"][0]), 1e-5)

    def test_loss_of_grip_prevents_assembly(self):
        from examples.factory_contacts import prepare, simulate

        frames, report = simulate(prepare(), grip=0.005)
        self.assertFalse(report["passed"])
        self.assertNotIn("neck_lock", report["events"])
        self.assertNotIn("socket_lock", report["events"])
        self.assertGreater(math.dist(frames[8 * 24]["head"][0], (0, -0.35, 1.86)), 0.1)

    def test_loss_of_traction_misses_shuttle(self):
        from examples.factory_contacts import prepare, simulate

        _, report = simulate(prepare(), traction=0.1)
        self.assertFalse(report["passed"])
        self.assertGreater(report["end_error_mm"], 100)
