"""Integration tests for Agent3D 0.8: animation, rigging, IK, spring physics, and GIF/MP4 export."""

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
from agent3d.animate import render_media
from agent3d.assembly import Engine, execute_scene
from agent3d.planner import propose
from agent3d.solid import compile_doc


def load_example(name):
    return json.loads((HERE / "examples" / f"{name}.json").read_text())


def read_glb_meta(blob):
    jlen = int.from_bytes(blob[12:16], "little")
    return json.loads(blob[20 : 20 + jlen])


class Version08Tests(unittest.TestCase):
    def test_character_multiclip_rig_and_media(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "char"
            res = execute_scene(root, "apply", load_example("character"), 0, engine)
            self.assertEqual(res["animation"]["clips"], ["idle", "walk", "wave"])
            self.assertEqual(res["animation"]["rigs"], ["hero"])
            self.assertGreater(res["geometry"]["hero"]["volume"], 0.01)
            self.assertGreater(res["geometry"]["hat"]["volume"], 0.001)

            glb_blob = studio.export(root, res)
            gltf = read_glb_meta(glb_blob)
            self.assertEqual(len(gltf.get("skins", [])), 1)
            self.assertEqual(
                sorted(a.get("name") for a in gltf.get("animations", [])),
                ["idle", "walk", "wave"],
            )

            gif_info = execute_scene(
                root,
                "render_video",
                {"format": "gif", "clip": "wave", "frames": 8, "size": "320x240"},
                engine=engine,
            )
            gif_bytes = Path(gif_info["file"]).read_bytes()
            self.assertEqual(gif_bytes[:4], b"GIF8")
            self.assertGreater(len(gif_bytes), 1000)

            mp4_info = execute_scene(
                root,
                "render_video",
                {"format": "mp4", "clip": "idle", "frames": 8, "size": "320x240"},
                engine=engine,
            )
            mp4_bytes = Path(mp4_info["file"]).read_bytes()
            self.assertIn(b"ftyp", mp4_bytes[:32])
            self.assertGreater(len(mp4_bytes), 1000)

    def test_track_keyframes_and_follow(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "track"
            res = execute_scene(root, "apply", load_example("track"), 0, engine)
            self.assertTrue(res["animation"]["animated"])
            self.assertEqual(res["animation"]["frames"], 48)
            glb_blob = studio.export(root, res)
            gltf = read_glb_meta(glb_blob)
            self.assertTrue(gltf.get("animations"))
            self.assertGreaterEqual(len(gltf["animations"][0].get("channels", [])), 3)

            # Verify verify action succeeds on animated scene
            v = execute_scene(root, "verify", engine=engine)
            self.assertEqual(v["revision"], 1)

    def test_offline_anim_commands(self):
        base = {
            "mode": "solid",
            "params": {},
            "objects": {"cube": {"shape": ["box", 0.2, 0.2, 0.2], "color": "#4f7fa3"}},
        }
        d1, p1, _ = propose("local", "вращай 120", base, "cube")
        self.assertIn("Вращение", p1)
        self.assertEqual(d1["objects"]["cube"]["animate"]["rotate"]["spin"], [0, 0, 120.0])

        d2, p2, _ = propose("local", "подпрыгивание 30 см", base, "cube")
        self.assertIn("Прыжки", p2)
        self.assertIn("move", d2["objects"]["cube"]["animate"])

        d3, p3, _ = propose("local", "движение по кругу 0.8 м", base, "cube")
        self.assertIn("кругу", p3)
        self.assertIn("follow", d3["objects"]["cube"]["animate"])

        d4, p4, _ = propose("local", "создай персонажа", base, "cube")
        self.assertIn("biped", p4)
        self.assertIn("hero", d4["rigs"])

        d5, p5, _ = propose("local", "ходьба", d4, "hero")
        self.assertIn("ходьба", p5)
        self.assertEqual(d5["rigs"]["hero"]["pose"]["cycle"], "walk")

    def test_invalid_anim_rejected(self):
        bad_ease = {
            "mode": "solid",
            "animation": {"fps": 24, "frames": 24},
            "objects": {
                "a": {
                    "shape": ["box", 0.2, 0.2, 0.2],
                    "animate": {"move": {"keys": [[0, [0, 0, 0]], [1, [0, 0, 1]]], "ease": "teleport"}},
                }
            },
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_ease)

        bad_time = {
            "mode": "solid",
            "animation": {"fps": 24, "frames": 24},
            "objects": {
                "a": {
                    "shape": ["box", 0.2, 0.2, 0.2],
                    "animate": {"move": {"keys": [[1.0, [0, 0, 0]], [0.5, [0, 0, 1]]]}},
                }
            },
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_time)

        bad_rig = {
            "mode": "solid",
            "objects": {"a": {"shape": ["box", 0.2, 0.2, 0.2], "rig": "ghost"}},
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_rig)

    def test_clip_injection_and_bad_camera_rejected(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "char"
            execute_scene(root, "apply", load_example("character"), 0, engine)
            for evil in ('x")\nload("/etc/passwd")\n#', 'wave"\r\nX-Injected: 1', "unknown_clip"):
                with self.assertRaises(ValueError):
                    execute_scene(
                        root,
                        "render_video",
                        {"format": "gif", "clip": evil, "frames": 4, "size": "320x240"},
                        engine=engine,
                    )
            with self.assertRaises(ValueError):
                execute_scene(
                    root,
                    "render_photo",
                    {"size": "320x240", "spp": 8, "camera": {"at": [1, -1, 1], "look": [0, 0, 0], "fov": 999}},
                    engine=engine,
                )


class AnimateMCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_animate_action_and_mcp(self):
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

                await call(
                    action="apply",
                    data={
                        "mode": "solid",
                        "params": {},
                        "objects": {
                            "box1": {"shape": ["box", 0.2, 0.2, 0.2], "color": "#579eb1"}
                        },
                    },
                    expected=0,
                )
                r1 = await call(
                    action="animate",
                    data={"kind": "spin", "id": "box1", "xyz": [0, 0, 180]},
                    expected=1,
                )
                self.assertTrue(r1["animation"]["animated"])

                r2 = await call(
                    action="animate",
                    data={"kind": "bounce", "id": "box1", "amplitude": 0.3},
                    expected=2,
                )
                self.assertTrue(r2["animation"]["animated"])

                vid = await call(
                    action="render_video",
                    data={"format": "gif", "frames": 6, "size": "320x240"},
                )
                self.assertEqual(Path(vid["file"]).read_bytes()[:4], b"GIF8")

                r3 = await call(
                    action="animate",
                    data={"kind": "clear_anim", "id": "box1"},
                    expected=3,
                )
                self.assertNotIn("animation", r3)

                back = await call(action="rollback", expected=4)
                self.assertEqual(back["sha256"], r2["sha256"])
