"""Integration tests for Agent3D 0.7: multi-view, local region edits, and discrepancy detection."""

import base64
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import agent3d.studio as studio
import agent3d.visual as visual
from agent3d.desk import HERE, DEMOS
from agent3d.assembly import Engine, execute_scene
from agent3d.planner import propose


def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def bracket_refs():
    return {
        v: b64(HERE / "web" / "samples" / f"bracket_{v}.png")
        for v in ("front", "side", "top")
    }


def bracket_spec():
    return json.loads((HERE / "examples" / "bracket.json").read_text())


class MultiViewStub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        content = json.loads(self.rfile.read(int(self.headers["Content-Length"])))[
            "messages"
        ][0]["content"]
        self.server.samples.append(content)
        n = len(self.server.samples)
        answer = (
            {"plan": "Первый шаг по 3 видам", "params": {"base_w": 0.28}}
            if n == 1
            else {"plan": "Коррекция ширины", "params": {"base_w": 0.25}}
        )
        self.send_response(200)
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {"choices": [{"message": {"content": json.dumps(answer)}}]}
            ).encode()
        )


class Version07Tests(unittest.TestCase):
    def test_multiview_complex_reconstruct(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td, patch.object(studio, "engine", engine):
            root = Path(td) / "scene"
            execute_scene(
                root,
                "apply",
                {
                    "mode": "solid",
                    "params": {},
                    "objects": {
                        "block": {"shape": ["box", 0.2, 0.2, 0.2], "color": "#579eb1"}
                    },
                },
                0,
                engine,
            )
            job = visual.Job(
                root,
                1,
                {
                    "provider": "silhouette",
                    "text": "",
                    "references": bracket_refs(),
                    "height": 0.18,
                    "limit": 3,
                },
            )
            job.run(studio)
            self.assertEqual(job.status, "ready", job.events)
            token = job.result["token"]
            self.addCleanup(studio.remove, token)
            cand = studio.pending[token]
            self.assertEqual(cand["spec"]["mode"], "solid")
            self.assertEqual(len(cand["images"]), 4)
            self.assertIn("diff_front", cand["named_images"])
            self.assertIn("diff_side", cand["named_images"])
            self.assertIn("diff_top", cand["named_images"])
            diff = job.result["diff"]
            self.assertGreater(diff["overall_iou"], 0.90)
            for v in ("front", "side", "top"):
                self.assertGreater(diff["views"][v]["iou"], 0.90)
            self.assertEqual(diff["views"]["side"]["ren_holes"], 1)
            self.assertEqual(diff["views"]["top"]["ren_holes"], 1)

    def test_local_offline_region_commands(self):
        spec = {
            "mode": "solid",
            "params": {},
            "objects": {
                "block": {"shape": ["box", 0.2, 0.2, 0.2], "color": "#4f7fa3"}
            },
        }
        doc1, plan1, _ = propose("local", "фаска 5 мм", spec, "block")
        self.assertIn("Фаска", plan1)
        self.assertEqual(doc1["objects"]["block"]["ops"][-1]["op"], "bevel")

        doc2, plan2, _ = propose("local", "отверстие 20 мм сверху", spec, "block")
        self.assertIn("Отверстие", plan2)
        self.assertEqual(doc2["objects"]["block"]["ops"][-1]["op"], "cut")

        doc3, plan3, _ = propose("local", "углуби грань на 10 мм", spec, "block")
        self.assertIn("Смещение", plan3)
        self.assertEqual(doc3["objects"]["block"]["ops"][-1]["op"], "inset")

        doc4, plan4, _ = propose("local", "оболочка 8 мм", spec, "block")
        self.assertIn("Оболочка", plan4)
        self.assertEqual(doc4["objects"]["block"]["ops"][-1]["op"], "shell")

    def test_automatic_discrepancy_detection(self):
        engine = Engine()
        self.addCleanup(engine.close)
        refs = bracket_refs()
        with tempfile.TemporaryDirectory() as td:
            base_dir = Path(td) / "base"
            execute_scene(base_dir, "apply", bracket_spec(), 0, engine)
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

    def test_multiview_llm_receives_all_views_and_diff(self):
        api = ThreadingHTTPServer(("127.0.0.1", 0), MultiViewStub)
        api.samples = []
        threading.Thread(target=api.serve_forever, daemon=True).start()
        self.addCleanup(api.server_close)
        self.addCleanup(api.shutdown)
        engine = Engine()
        self.addCleanup(engine.close)
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(studio, "engine", engine),
            patch.dict(
                os.environ,
                {
                    "COMPATIBLE_MODEL": "stub",
                    "COMPATIBLE_URL": f"http://127.0.0.1:{api.server_port}/v1/chat/completions",
                    "COMPATIBLE_API_KEY": "",
                },
            ),
        ):
            root = Path(td) / "bracket"
            execute_scene(root, "apply", bracket_spec(), 0, engine)
            job = visual.Job(
                root,
                1,
                {
                    "provider": "compatible",
                    "text": "Сопоставь модель с тремя видами",
                    "references": bracket_refs(),
                    "limit": 2,
                    "cost": 0,
                    "budget": 0,
                },
            )
            job.run(studio)
            self.assertEqual(job.status, "ready", job.events)
            self.addCleanup(studio.remove, job.result["token"])
            # Step 1: text + 3 refs = 4 items. Step 2: text + 3 refs + 4 renders + 3 diffs = 11 items.
            self.assertEqual([len(v) for v in api.samples], [4, 11])
            self.assertIn("discrepancy_report", api.samples[1][0]["text"])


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
