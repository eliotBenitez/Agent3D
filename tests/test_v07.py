"""Integration tests for Agent3D 0.7: multi-view, local region edits, and discrepancy detection."""

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from agent3d.desk import HERE
from agent3d.assembly import Engine, execute_scene


def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def bracket_spec():
    return json.loads((HERE / "examples" / "bracket.json").read_text())


class Version07Tests(unittest.TestCase):
    def test_automatic_discrepancy_detection(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            base_dir = Path(td) / "base"
            execute_scene(base_dir, "apply", bracket_spec(), 0, engine)
            preview = execute_scene(base_dir, "preview", engine=engine)["files"]
            by_view = {Path(p).stem: p for p in preview}
            refs = {v: b64(by_view[v]) for v in ("front", "side", "top")}
            same = execute_scene(base_dir, "diff", {"references": refs}, engine=engine)
            self.assertGreater(same["overall_iou"], 0.98)
            self.assertFalse(
                any(i["kind"] in ("missing", "excess", "holes") for i in same["issues"])
            )

            # Remove the through-hole and add a visible boss on the right side.
            mod_dir = Path(td) / "mod"
            mod_spec = bracket_spec()
            mod_spec["objects"]["bracket"]["ops"] = mod_spec["objects"]["bracket"]["ops"][:-1]
            execute_scene(mod_dir, "apply", mod_spec, 0, engine)
            execute_scene(
                mod_dir,
                "region",
                {
                    "id": "bracket",
                    "kind": "add_boss",
                    "side": "right",
                    "radius": 0.035,
                    "depth": 0.09,
                },
                1,
                engine,
            )
            diff = execute_scene(mod_dir, "diff", {"references": refs}, engine=engine)
            self.assertLess(diff["overall_iou"], same["overall_iou"] - 0.04)
            self.assertTrue(any(i["kind"] == "excess" for i in diff["issues"]))
            self.assertTrue(any(i["kind"] == "holes" for i in diff["issues"]))
            self.assertIn("bracket", diff["affected_objects"])


class RegionMCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_region_edits_and_mcp(self):
        with tempfile.TemporaryDirectory() as td:
            params = StdioServerParameters(
                env={k: os.environ[k] for k in ("BA", "BOB") if k in os.environ},
                command=sys.executable,
                args=["-m", "agent3d.server", td],
            )
            async with stdio_client(params) as io, ClientSession(*io) as client:
                await client.initialize()

                async def call(**kw):
                    r = await client.call_tool("assembly", kw)
                    self.assertFalse(r.is_error, r.content)
                    return json.loads(r.content[0].text)

                base = await call(
                    action="apply",
                    data={
                        "mode": "solid",
                        "params": {},
                        "objects": {
                            "block": {
                                "shape": ["box", 0.2, 0.2, 0.2],
                                "at": [0, 0, 0.1],
                                "color": "#4f7fa3",
                            }
                        },
                    },
                    expected=0,
                )
                v0 = base["geometry"]["block"]["volume"]

                r1 = await call(
                    action="region",
                    data={"id": "block", "kind": "inset", "side": "front", "amount": 0.02, "depth": -0.02},
                    expected=1,
                )
                self.assertLess(r1["geometry"]["block"]["volume"], v0)

                r2 = await call(
                    action="region",
                    data={"id": "block", "kind": "cut_hole", "side": "top", "radius": 0.02, "depth": 0.05},
                    expected=2,
                )
                self.assertLess(r2["geometry"]["block"]["volume"], r1["geometry"]["block"]["volume"])

                r3 = await call(
                    action="region",
                    data={"id": "block", "kind": "add_boss", "side": "right", "radius": 0.02, "depth": 0.04},
                    expected=3,
                )
                self.assertGreater(r3["geometry"]["block"]["volume"], r2["geometry"]["block"]["volume"])

                r4 = await call(
                    action="region",
                    data={"id": "block", "kind": "bevel", "side": "top", "width": 0.005, "segments": 2},
                    expected=4,
                )
                self.assertGreater(r4["geometry"]["block"]["faces"], 10)

                r5 = await call(
                    action="region",
                    data={"id": "block", "kind": "bisect", "side": "top", "offset": 0.06},
                    expected=5,
                )
                self.assertLess(r5["geometry"]["block"]["volume"], r4["geometry"]["block"]["volume"])

                r6 = await call(
                    action="rollback",
                    expected=6,
                )
                self.assertEqual(r6["sha256"], r4["sha256"])

                # Test shell on a fresh box as well.
                fresh = await call(
                    action="apply",
                    data={
                        "mode": "solid",
                        "params": {},
                        "objects": {
                            "box1": {"shape": ["box", 0.2, 0.2, 0.2], "color": "#579eb1"}
                        },
                    },
                    expected=7,
                )
                shelled = await call(
                    action="region",
                    data={"id": "box1", "kind": "shell", "side": "top", "thickness": 0.015, "open_top": True},
                    expected=8,
                )
                self.assertLess(shelled["geometry"]["box1"]["volume"], fresh["geometry"]["box1"]["volume"])
