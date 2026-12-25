"""Unit and Bob-free roundtrip tests for glTF 2.0 Skinning, IK & Constraints."""

import json
import math
from pathlib import Path
import tempfile
import unittest

from agent3d.glb_tools import inspect_glb, read_glb
from agent3d.rigging import (
    RIG_PRESETS,
    apply_constraints,
    build_preset_bones,
    compute_skin_weights,
    solve_fabrik,
    solve_two_bone_ik,
    validate_skin_rig_op,
)
from agent3d.sdk import Scene
from agent3d.solid import make_resolvers

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


class RiggingTests(unittest.TestCase):
    def setUp(self):
        self.num, self.vec = make_resolvers({})

    def test_presets_and_validation(self):
        for preset in RIG_PRESETS:
            bones = build_preset_bones(preset, size=1.0)
            self.assertGreaterEqual(len(bones), 3, preset)
            op = {"op": "skin_rig", "id": "m", "preset": preset, "frames": 12, "fps": 24}
            oid, is_anim, fps, frames = validate_skin_rig_op(op, {"m"}, self.num, self.vec)
            self.assertEqual(oid, "m")
            self.assertFalse(is_anim)
            self.assertEqual((fps, frames), (24, 12))

        # Cycle rejected
        bad_cycle = {
            "op": "skin_rig",
            "id": "m",
            "bones": [
                {"name": "a", "head": [0, 0, 0], "tail": [0, 0, 1], "parent": "b"},
                {"name": "b", "head": [0, 0, 1], "tail": [0, 0, 2], "parent": "a"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            validate_skin_rig_op(bad_cycle, {"m"}, self.num, self.vec)

        # Missing parent rejected
        bad_parent = {
            "op": "skin_rig",
            "id": "m",
            "bones": [{"name": "a", "head": [0, 0, 0], "tail": [0, 0, 1], "parent": "ghost"}],
        }
        with self.assertRaisesRegex(ValueError, "Unknown parent"):
            validate_skin_rig_op(bad_parent, {"m"}, self.num, self.vec)

        # Duplicate bone name rejected
        bad_dup = {
            "op": "skin_rig",
            "id": "m",
            "bones": [
                {"name": "a", "head": [0, 0, 0], "tail": [0, 0, 1], "parent": None},
                {"name": "a", "head": [0, 0, 1], "tail": [0, 0, 2], "parent": None},
            ],
        }
        with self.assertRaisesRegex(ValueError, "Duplicate bone"):
            validate_skin_rig_op(bad_dup, {"m"}, self.num, self.vec)

    def test_skin_weights_normalized_and_local(self):
        bones = build_preset_bones("arm", size=1.0)
        verts = [(0.05, 0.0, 0.1), (0.05, 0.0, 0.6), (0.05, 0.0, 1.1)]

        j_cap, w_cap = compute_skin_weights(verts, bones, mode="capsule", falloff=4.0)
        for j, w in zip(j_cap, w_cap):
            self.assertEqual(len(j), 4)
            self.assertEqual(len(w), 4)
            self.assertAlmostEqual(sum(w), 1.0, places=6)
        self.assertEqual(j_cap[0][0], 0)
        self.assertEqual(j_cap[1][0], 1)
        self.assertEqual(j_cap[2][0], 2)

        j_rig, w_rig = compute_skin_weights(verts, bones, mode="rigid")
        self.assertEqual([j[0] for j in j_rig], [0, 1, 2])
        for w in w_rig:
            self.assertEqual(w, (1.0, 0.0, 0.0, 0.0))

    def test_two_bone_ik_accuracy_and_pole(self):
        root, mid, end = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)
        target = (0.0, 1.2, 0.6)
        pole_pos = (0.0, 2.0, 1.5)
        r, m, e = solve_two_bone_ik(root, mid, end, target, pole=pole_pos)
        self.assertAlmostEqual(_dist(r, m), 1.0, places=5)
        self.assertAlmostEqual(_dist(m, e), 1.0, places=5)
        self.assertAlmostEqual(_dist(e, target), 0.0, places=4)
        # Elbow should bend toward positive +Y/+Z pole side
        self.assertGreater(m[2], 0.6)

    def test_fabrik_multibone_chain(self):
        pts = [(0.0, 0.0, float(i)) for i in range(5)]
        target = (1.5, 0.5, 2.0)
        solved = solve_fabrik(pts, target, iterations=32, tolerance=1e-4)
        self.assertAlmostEqual(_dist(solved[0], pts[0]), 0.0, places=6)
        self.assertAlmostEqual(_dist(solved[-1], target), 0.0, places=3)
        for i in range(4):
            self.assertAlmostEqual(_dist(solved[i], solved[i + 1]), 1.0, places=4)

    def test_constraints_look_at_and_limit(self):
        bones = build_preset_bones("arm", size=1.0)
        base_rots = [(1.0, 0.0, 0.0, 0.0)] * len(bones)
        heads = [tuple(b["head"]) for b in bones]
        out = apply_constraints(
            base_rots,
            heads,
            bones,
            [
                {"type": "look_at", "bone": "upper", "target": [1.0, 0.0, 0.4]},
                {"type": "copy_rotation", "bone": "lower", "source": "upper", "influence": 0.5},
                {"type": "limit_rotation", "bone": "upper", "min_deg": [-15, -15, -15], "max_deg": [15, 15, 15]},
            ],
        )
        # After look_at + copy_rotation + limit, lower differs from identity and upper is clamped
        self.assertNotEqual(out[1], base_rots[1])
        self.assertNotEqual(out[2], base_rots[2])

    def test_bob_free_skinned_glb_roundtrip(self):
        doc = json.loads((EXAMPLES / "rigged_arm.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            with Scene(td) as s:
                r1 = s.apply(doc)
                self.assertEqual(r1["revision"], 1)
                glb_path = Path(td) / r1["file"]
                gltf, _bin = read_glb(glb_path)
                self.assertIn("skins", gltf)
                self.assertEqual(len(gltf["skins"]), 1)
                skin = gltf["skins"][0]
                self.assertEqual(len(skin["joints"]), 3)
                self.assertIn("inverseBindMatrices", skin)

                prim = gltf["meshes"][0]["primitives"][0]
                self.assertIn("JOINTS_0", prim["attributes"])
                self.assertIn("WEIGHTS_0", prim["attributes"])
                self.assertIn("skin", gltf["nodes"][0])

                self.assertIn("animations", gltf)
                self.assertEqual(gltf["animations"][0]["name"], "arm_reach")
                self.assertGreaterEqual(len(gltf["animations"][0]["channels"]), 2)

                info = inspect_glb(glb_path, solid=True)
                self.assertIn("_animation", info)
                self.assertTrue(info["_animation"]["armatures"])
                self.assertIn("arm_reach", info["_animation"]["actions"])


if __name__ == "__main__":
    unittest.main()
