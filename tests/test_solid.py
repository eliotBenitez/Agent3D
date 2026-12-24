import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d.desk import HERE, DEMOS
from agent3d.assembly import execute_scene, solve


def example(name):
    return json.loads((HERE / "examples" / f"{name}.json").read_text())


class Solids(unittest.TestCase):
    def test_reject_crossing(self):
        with tempfile.TemporaryDirectory() as t:
            doc = example("joint")
            doc["params"]["tilt"] = -30
            with self.assertRaisesRegex(ValueError, "forbidden surface"):
                execute_scene(t, "apply", doc, 0)
            self.assertFalse((Path(t) / "assembly.json").exists())

    def test_patterns(self):
        parts = {
            "profile": {
                "shape": ["extrude", [[0, 0], [0.1, 0], [0, 0.1]], 0.02],
                "ops": [
                    {"op": "move", "xyz": [0.1, 0, 0]},
                    {"op": "mirror", "axis": "x"},
                    {"op": "array", "count": 2, "step": [0, 0.3, 0]},
                ],
            },
            "ring": {"shape": ["torus", 0.1, 0.02], "genus": 1, "at": [1, 0, 0]},
            "lens": {
                "shape": ["box", 0.2, 0.2, 0.2],
                "ops": [{"op": "intersect", "shape": ["sphere", 0.13]}],
                "at": [2, 0, 0],
                "rotate": [21, 15, 37],
            },
        }
        with tempfile.TemporaryDirectory() as t:
            out = execute_scene(t, "apply", {"mode": "solid", "objects": parts}, 0)[
                "geometry"
            ]
            self.assertEqual(out["profile"]["components"], 4)
            self.assertAlmostEqual(out["profile"]["volume"], 0.0004)
            self.assertEqual(out["lens"]["genus"], 0)

    def test_case(self):
        with tempfile.TemporaryDirectory() as t:
            a = execute_scene(t, "apply", example("enclosure"), 0)
            b = execute_scene(t, "set", {"slot": 0.009}, 1)
            self.assertAlmostEqual(
                a["geometry"]["case"]["volume"] - b["geometry"]["case"]["volume"],
                11 * 0.003 * 0.08 * 0.008,
                places=8,
            )

    def test_invalid(self):
        for op in [{"op": "raw"}, {"op": "array", "count": 500, "step": [1, 0, 0]}]:
            doc = example("flange")
            doc["objects"]["flange"]["ops"].append(op)
            with self.assertRaises(ValueError):
                solve(doc)

    def test_flange(self):
        with tempfile.TemporaryDirectory() as t:
            a = execute_scene(t, "apply", example("flange"), 0)
            self.assertEqual(a["geometry"]["flange"]["genus"], 9)
            selected = execute_scene(
                t, "faces", {"id": "flange", "side": "top", "outer": True}
            )
            self.assertAlmostEqual(
                selected["area_m2"],
                32 * math.sin(math.tau / 64) * (0.084**2 - 0.055**2),
                places=7,
            )
            with self.assertRaisesRegex(ValueError, "wrong genus"):
                execute_scene(t, "patch", {"flange": {"genus": 8}}, 1)
            self.assertEqual(execute_scene(t, "verify")["revision"], 1)


class Articulation(unittest.IsolatedAsyncioTestCase):
    async def test_arm(self):
        with tempfile.TemporaryDirectory() as t:
            params = StdioServerParameters(
                env={k: os.environ[k] for k in ("BA", "BOB") if k in os.environ},
                command=sys.executable,
                args=["-m", "agent3d.server", t],
            )
            async with stdio_client(params) as io, ClientSession(*io) as client:
                await client.initialize()

                async def call(**kw):
                    r = await client.call_tool("assembly", kw)
                    self.assertFalse(r.is_error, r.content)
                    return json.loads(r.content[0].text)

                a = await call(action="apply", data=example("joint"), expected=0)
                b = await call(
                    action="set", data={"elbow": 104, "tilt": -84}, expected=1
                )
                self.assertEqual(a["pid"], b["pid"])
                self.assertTrue(b["reused_geometry"])
                self.assertNotIn("arm", b["changed"])
                self.assertIn("bulb", b["changed"])
                for rev in (a, b):
                    g = rev["geometry"]
                    self.assertAlmostEqual(
                        math.dist(g["head"]["origin"], g["joint"]["origin"]),
                        0.39,
                        places=6,
                    )
                back = await call(action="rollback", expected=2)
                self.assertEqual(back["sha256"], a["sha256"])
