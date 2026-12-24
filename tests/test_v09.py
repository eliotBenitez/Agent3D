"""Integration tests for Agent3D 0.9: PBR materials, organic primitives, lighting, and photo render."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import agent3d.studio as studio
from agent3d.desk import HERE, DEMOS
from agent3d.assembly import Engine, execute_scene
from agent3d.planner import propose
from agent3d.solid import compile_doc


def load_example(name):
    return json.loads((HERE / "examples" / f"{name}.json").read_text())


def read_glb_meta(blob):
    jlen = int.from_bytes(blob[12:16], "little")
    return json.loads(blob[20 : 20 + jlen])


class Version09Tests(unittest.TestCase):
    def test_showcase_organics_pbr_and_photo(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "showcase"
            res = execute_scene(root, "apply", load_example("showcase"), 0, engine)
            self.assertEqual(
                sorted(res["geometry"]),
                ["badge", "canopy", "gear", "orb", "plinth", "ribbon"],
            )
            self.assertEqual(res["geometry"]["gear"]["genus"], 1)

            glb_blob = studio.export(root, res)
            gltf = read_glb_meta(glb_blob)
            mats = {m["name"]: m for m in gltf.get("materials", [])}
            self.assertIn("KHR_materials_transmission", mats["m_orb"].get("extensions", {}))
            self.assertIn("KHR_materials_clearcoat", mats["m_gear"].get("extensions", {}))
            self.assertIn("KHR_materials_emissive_strength", mats["m_ribbon"].get("extensions", {}))

            photo = execute_scene(
                root,
                "render_photo",
                {"size": "480x360", "spp": 12},
                engine=engine,
            )
            png = Path(photo["file"]).read_bytes()
            self.assertEqual(png[:4], b"\x89PNG")
            self.assertGreater(len(png), 5000)

    def test_thread_deform_and_fur(self):
        engine = Engine()
        self.addCleanup(engine.close)
        doc = {
            "mode": "solid",
            "params": {},
            "scene": {
                "world": {"physical": 2.5, "sun": [1, -1, 0.7]},
                "render": {"photo": False, "tonemap": "aces"},
            },
            "objects": {
                "bolt": {
                    "shape": ["thread", 0.02, 0.025, 0.008, 4],
                    "at": [-0.08, 0, 0],
                    "material": {"preset": "steel", "wear": 0.2},
                },
                "arch": {
                    "shape": ["box", 0.04, 0.04, 0.16],
                    "at": [0.08, 0, 0.08],
                    "ops": [
                        {
                            "op": "deform",
                            "kind": "curve",
                            "axis": "z",
                            "path": [[0, 0, 0], [0.03, 0, 0.08], [0, 0, 0.16]],
                        }
                    ],
                    "material": {
                        "color": "#7b5a3c",
                        "roughness": 0.85,
                        "fur": {"length": 0.015, "density": 0.5, "thick": 0.002},
                    },
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "org"
            res = execute_scene(root, "apply", doc, 0, engine)
            self.assertGreater(res["geometry"]["bolt"]["volume"], 0)
            self.assertGreater(res["geometry"]["arch"]["volume"], 0)
            photo = execute_scene(
                root,
                "render_photo",
                {"size": "320x240", "spp": 8},
                engine=engine,
            )
            self.assertEqual(Path(photo["file"]).read_bytes()[:4], b"\x89PNG")

    def test_offline_material_and_light_commands(self):
        base = {
            "mode": "solid",
            "params": {},
            "objects": {"cube": {"shape": ["box", 0.2, 0.2, 0.2], "color": "#557799"}},
        }
        d1, p1, _ = propose("local", "сделай стеклом", base, "cube")
        self.assertIn("стекло", p1)
        self.assertEqual(d1["objects"]["cube"]["material"]["preset"], "glass")

        d2, p2, _ = propose("local", "золото", base, "cube")
        self.assertIn("золото", p2)
        self.assertEqual(d2["objects"]["cube"]["material"]["preset"], "gold")

        d3, p3, _ = propose("local", "свет закат", base, "cube")
        self.assertIn("закат", p3)
        self.assertIn("physical", d3["scene"]["world"])

        d4, p4, _ = propose("local", "создай витрину", base, "cube")
        self.assertIn("витрин", p4)
        self.assertIn("plinth", d4["objects"])

    def test_invalid_material_and_scene_rejected(self):
        bad_shader = {
            "mode": "solid",
            "objects": {
                "a": {"shape": ["box", 0.2, 0.2, 0.2], "material": {"shader": "plasma"}}
            },
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_shader)

        bad_ior = {
            "mode": "solid",
            "objects": {
                "a": {"shape": ["box", 0.2, 0.2, 0.2], "material": {"ior": 9.5}}
            },
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_ior)

        bad_light = {
            "mode": "solid",
            "scene": {"lights": [{"kind": "laser", "power": 50}]},
            "objects": {"a": {"shape": ["box", 0.2, 0.2, 0.2]}},
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_light)

        bad_text = {
            "mode": "solid",
            "objects": {"a": {"shape": ["text3d", 'HI");drop()', 0.1, 0.02]}},
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_text)


class MaterialMCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_material_and_light_mcp(self):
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

                r0 = await call(
                    action="apply",
                    data={
                        "mode": "solid",
                        "params": {},
                        "objects": {
                            "sphere1": {"shape": ["sphere", 0.15], "at": [0, 0, 0.15]}
                        },
                    },
                    expected=0,
                )
                r1 = await call(
                    action="material",
                    data={"id": "sphere1", "preset": "glass", "roughness": 0.02},
                    expected=1,
                )
                self.assertEqual(r1["revision"], 2)

                r2 = await call(
                    action="material",
                    data={"scene_preset": "sunset"},
                    expected=2,
                )
                self.assertEqual(r2["revision"], 3)

                pic = await call(
                    action="render_photo",
                    data={"size": "320x240", "spp": 8},
                )
                self.assertEqual(Path(pic["file"]).read_bytes()[:4], b"\x89PNG")

                back = await call(action="rollback", expected=3)
                self.assertEqual(back["sha256"], r1["sha256"])
