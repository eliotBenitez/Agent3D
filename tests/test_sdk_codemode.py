"""Unit and MCP integration tests for Agent3D Code Mode (Python SDK + run_code)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d.sdk import Scene, run_code_snippet

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from test_agent_pipeline import _make_textured_cube_glb


class TestSDKAndCodeMode(unittest.TestCase):
    def test_scene_sdk_full_workflow(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            proj = td_p / "sdk_proj"
            glb = td_p / "textured.glb"
            _make_textured_cube_glb(glb, (30, 180, 170), (128, 128, 255))

            with Scene(proj) as s:
                self.assertEqual(s.revision, 0)
                cat = s.catalog()
                self.assertTrue(cat["pbr_textures_preserved"])

                s.apply(
                    {
                        "mode": "solid",
                        "params": {"r": 0.22},
                        "objects": {
                            "base": {
                                "shape": ["cylinder", "$r", 0.04],
                                "at": [0.0, 0.0, 0.02],
                                "material": {"preset": "obsidian"},
                            },
                            "orb": {
                                "shape": ["sphere", 0.07],
                                "at": [-0.08, 0.0, 0.11],
                                "material": {"preset": "gold"},
                            },
                        },
                    }
                )
                self.assertEqual(s.revision, 1)

                s.add_asset("arch_frame", id="arch", at=[0.0, 0.26, 0.18], material={"preset": "titanium"})
                s.import_mesh(glb, id="prop", at=[0.1, -0.02, 0.12])
                s.set_lighting("gallery")
                s.set_material("orb", preset="chrome")
                s.set_params(r=0.25)

                v = s.verify()
                self.assertEqual(v["revision"], 6)

                photo = s.render_photo(size="320x240", spp=8)
                self.assertTrue(Path(photo["file"]).is_file())
                self.assertGreater(photo["bytes"], 500)

                summ = s.summary()
                self.assertEqual(summ["revision"], 6)
                self.assertIn("arch", summ["objects"])
                self.assertIn("prop", summ["imports"])
                self.assertEqual(summ["params"]["r"], 0.25)

                s.rollback()
                self.assertEqual(s.revision, 7)
                self.assertEqual(s.summary()["params"]["r"], 0.22)

    def test_run_code_snippet_loop_and_sandbox(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "code_proj"
            code = """
objs = {
    "pad": {"shape": ["cylinder", 0.35, 0.03], "at": [0.0, 0.0, 0.015], "material": {"preset": "obsidian"}}
}
for i in range(6):
    ang = 2.0 * math.pi * i / 6.0
    objs[f"pillar_{i}"] = {
        "shape": ["box", 0.05, 0.05, 0.14],
        "at": [round(0.22 * math.cos(ang), 4), round(0.22 * math.sin(ang), 4), 0.10],
        "material": {"preset": "gold" if i % 2 == 0 else "titanium"},
    }
scene.apply({"mode": "solid", "params": {}, "objects": objs})
scene.set_lighting("studio")
photo = scene.render_photo(size="320x240", spp=8)
print("built pillars:", len(objs) - 1)
result = {"photo": photo["file"], "count": len(objs)}
"""
            out = run_code_snippet(proj, code)
            self.assertEqual(out["revision"], 2)
            self.assertIn("built pillars: 6", out["stdout"])
            self.assertEqual(out["result"]["count"], 7)
            self.assertTrue(Path(out["result"]["photo"]).is_file())

            # Sandbox must block open() and __import__
            with self.assertRaises(NameError):
                run_code_snippet(proj, "open('/etc/passwd').read()")
            with self.assertRaises(NameError):
                run_code_snippet(proj, "__import__('os').listdir('.')")

            # Failing script must leave committed revision intact
            with self.assertRaises(ValueError):
                run_code_snippet(proj, "scene.set_lighting('does_not_exist')")
            with Scene(proj) as s:
                self.assertEqual(s.revision, 2)

    def test_mcp_run_code_single_turn_scene_build(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "mcp_codemode"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("BOB", "PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    code = """
cat = scene.catalog()
scene.apply({
    "mode": "solid",
    "params": {"h": 0.16},
    "objects": {
        "plinth": {"shape": ["cylinder", 0.2, 0.04], "at": [0.0, 0.0, 0.02], "material": {"preset": "marble"}},
        "cube": {"shape": ["box", 0.1, 0.1, "$h"], "at": [0.0, 0.0, 0.12], "material": {"preset": "copper"}},
    },
})
scene.add_asset("crate_beveled", id="crate", at=[0.3, 0.0, 0.12])
scene.set_lighting("product_white")
scene.set_params(h=0.2)
photo = scene.render_photo(size="320x240", spp=8)
print("presets:", len(cat["materials"]))
result = {"photo": photo["file"], "bytes": photo["bytes"]}
"""
                    res = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(res.is_error, res.content)
                    payload = json.loads(res.content[0].text)
                    self.assertEqual(payload["revision"], 4)
                    self.assertIn("presets: 29", payload["stdout"])
                    self.assertEqual(payload["summary"]["params"]["h"], 0.2)
                    self.assertIn("crate", payload["summary"]["objects"])
                    self.assertTrue(Path(payload["result"]["photo"]).is_file())

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
