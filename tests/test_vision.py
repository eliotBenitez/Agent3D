import base64
import json
import os
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
import agent3d.studio as studio
import agent3d.visual as visual
from agent3d.desk import HERE, DEMOS
from agent3d.assembly import Engine, execute_scene
from agent3d.silhouette import profile, score


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))[
            "messages"
        ][0]["content"]
        self.server.samples.append(message)
        n = len(self.server.samples)
        answer = [
            {"plan": "first", "params": {"elbow": 98}},
            {"plan": "adjust", "params": {"elbow": 94}},
            {"done": True, "plan": "ok"},
        ][n - 1]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {"choices": [{"message": {"content": json.dumps(answer)}}]}
            ).encode()
        )


class Vision(unittest.TestCase):
    def test_images_refinement_budget_memory(self):
        api = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
        api.samples = []
        threading.Thread(target=api.serve_forever, daemon=True).start()
        self.addCleanup(api.server_close)
        self.addCleanup(api.shutdown)
        engine = Engine()
        self.addCleanup(engine.close)
        with (
            tempfile.TemporaryDirectory() as d,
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
            root = Path(d) / "scene"
            shutil.copytree(DEMOS / "joint", root)
            data = {
                "text": "test",
                "reference": base64.b64encode(
                    (HERE / "web/reference.png").read_bytes()
                ).decode(),
                "limit": 5,
                "provider": "compatible",
                "cost": 0.2,
                "budget": 0.4,
            }
            job = visual.Job(root, 2, data)
            job.run(studio)
            self.assertEqual(job.status, "ready", job.events)
            self.assertEqual(job.result["attempts"], 2)
            self.assertEqual(job.result["estimate"], 0.4)
            self.assertEqual([len(v) for v in api.samples], [2, 7])
            self.assertIn("98", api.samples[1][0]["text"])
            self.assertIn("discrepancy_report", api.samples[1][0]["text"])
            self.assertEqual(len(studio.history(root)), 2)
            token = job.result["token"]
            self.addCleanup(studio.remove, token)
            candidate = studio.pending[token]
            self.assertEqual(candidate["spec"]["params"]["elbow"], 94)
            self.assertEqual(len(candidate["images"]), 4)
            self.assertIn("diff_front", candidate["named_images"])
            self.assertGreater(job.result["diff"]["overall_iou"], 0.0)
            commit = execute_scene(root, "publish", candidate, 2, engine)
            self.assertEqual(commit["sha256"], candidate["sha256"])
            self.assertEqual(studio.history(root)[-1]["memory"], "adjust")

    def test_limit(self):
        job = visual.Job(DEMOS / "joint", 2, {"provider": "silhouette", "limit": 100})
        job.run(studio)
        self.assertEqual(job.status, "error")

    def test_cancel(self):
        job = visual.Job(DEMOS / "joint", 2, {"provider": "silhouette", "text": ""})
        job.cancel.set()
        job.run(studio)
        self.assertEqual(job.status, "cancelled")

    def test_profile(self):
        w, _ = profile((HERE / "web/reference.png").read_bytes())
        self.assertEqual(score(w, w), 1)
