"""Integration contracts for the optional agent extra."""

import importlib.util
import shutil
import tempfile
import unittest
from ctypes.util import find_library
from pathlib import Path

from agent3d.assembly import Engine
from agent3d.sdk import Scene, run_code_snippet

AGENTS = all(
    importlib.util.find_spec(m)
    for m in ("trimesh", "scipy", "embreex", "fcl", "rtree", "mmh3", "OpenEXR", "shapely")
)
PHOTO = shutil.which("g++") and find_library("embree4") and find_library("OpenImageDenoise")


@unittest.skipUnless(AGENTS, "Install the agents extra")
class AgentSessions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = Engine()
        self.addCleanup(self.engine.close)
        self.scene = Scene(self.root, engine=self.engine)
        self.scene.apply(
            {
                "mode": "solid",
                "params": {"width": 2},
                "objects": {
                    "desk": {"shape": ["box", "$width", 1, 0.2], "at": [0, 0, 0.1]},
                    "cup": {"shape": ["box", 0.2, 0.2, 0.3], "at": [0, 0, 0.8]},
                    "lid": {"shape": ["box", 0.1, 0.1, 0.02], "parent": "cup", "at": [0, 0, 0.16]},
                },
                "scene": {
                    "camera": {"at": [0, 0, 3], "look": [0, 0, 0], "fov": 42},
                    "lights": [{"kind": "point", "power": 100, "at": [1, 1, 2]}],
                },
            }
        )
        self.s = self.scene.session()

    def test_graph_placement_and_conflict(self):
        other = self.scene.session(name="other")
        self.s.annotate("desk", "table", ["furniture"])
        table = self.s.find("furniture")
        self.s.place("cup", on=table.surface(), near=table.edge("front"), margin=0.1)
        self.assertAlmostEqual(self.s.anchor("cup", "bottom")[2], 0.2, places=5)
        self.assertAlmostEqual(self.s.anchor("lid")[1], -0.3, places=5)
        self.assertTrue(self.s.check_support("cup")["supported"])
        self.assertEqual(self.scene.revision, 1)
        self.assertEqual(self.s.commit()["revision"], 2)
        other.move("cup", delta=[0.1, 0, 0])
        with self.assertRaisesRegex(ValueError, "Stale revision"):
            other.commit()
        self.assertTrue(other.status()["dirty"])
        other.reload()
        self.assertEqual(other.find("table").id, "desk")
        self.assertFalse(other.status()["dirty"])

    def test_queries_and_draft_rollback(self):
        self.assertAlmostEqual(self.s.distance("desk", "cup")["distance"], 0.45, places=5)
        hit = self.s.pick(40, 40, size=(80, 80))
        self.assertEqual(hit["id"], "lid")
        part = self.s.component(hit["primitive"], hit["face"])
        self.assertEqual(part["faces"], 12)
        self.assertTrue(self.s.section("desk", [0, 0, 0.1], [0, 0, 1]))
        self.assertEqual(len(self.s.sample_surface("desk", 8, side="top")), 8)
        self.assertFalse(self.s.self_intersections("desk"))
        self.assertTrue(self.s.set_params(width=3)["rebuild"])
        self.assertAlmostEqual(self.s.describe("desk")["size"][0], 3)
        self.s.discard()
        self.assertAlmostEqual(self.s.describe("desk")["size"][0], 2)

    def test_code_mode_persists_named_draft(self):
        run_code_snippet(
            self.root, 'scene.session().move("cup",delta=[.25,0,0])', engine=self.engine
        )
        output = run_code_snippet(
            self.root, 'result=scene.session().anchor("cup")', engine=self.engine
        )
        self.assertAlmostEqual(output["result"][0], 0.25)
        self.assertEqual(output["revision"], 1)

    @unittest.skipUnless(PHOTO, "Native renderer libraries unavailable")
    def test_resident_render_and_linear_passes(self):
        import numpy as np
        import OpenEXR

        first = self.s.preview(size=(100, 80), passes=True, exr=True)
        self.assertEqual(self.s.pixel(50, 40)["object"], "lid")
        self.assertGreater(self.s.mask("desk")["pixels"], 0)
        self.assertTrue(Path(self.s.dashboard()["file"]).is_file())
        layers = OpenEXR.File(first["files"]["exr"], separate_channels=True)
        self.assertIn("CryptoObject00.R", layers.channels())
        aux = self.s.last_frame[0]
        np.testing.assert_allclose(aux["raw"], aux["direct"] + aux["indirect"], atol=1e-5)
        second = self.s.preview(size=(100, 80), region=(20, 15, 60, 50), passes=True)
        self.assertEqual(first["renderer_pid"], second["renderer_pid"])
        np.testing.assert_allclose(aux["raw"][15:65, 20:80], self.s.last_frame[0]["raw"], atol=1e-5)
        self.s.move_light(0, power=20)
        self.s.move("cup", delta=[0.1, 0, 0])
        self.s.update_material("cup", roughness=0.5)
        third = self.s.preview(size=(100, 80), passes=True)
        self.assertEqual(first["renderer_pid"], third["renderer_pid"])
        self.assertEqual(third["updated_primitives"], 2)
        self.assertGreater(np.abs(self.s.last_frame[0]["motion"]).max(), 1)
