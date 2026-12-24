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
from agent3d.desk import HERE, DEMOS
from agent3d.assembly import Engine, execute_scene
from agent3d.planner import propose


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        angle = -30 if len(self.server.requests) == 1 else -86
        raw = json.dumps({"plan": "Change tilt", "params": {"tilt": angle}})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(
            json.dumps({"choices": [{"message": {"content": raw}}]}).encode()
        )


class PlannerTest(unittest.TestCase):
    def test_validate_repair_and_conflict(self):
        api = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        api.requests = []
        threading.Thread(target=api.serve_forever, daemon=True).start()
        self.addCleanup(api.server_close)
        self.addCleanup(api.shutdown)
        engine = Engine()
        self.addCleanup(engine.close)
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(studio, "engine", engine),
            patch.dict(
                os.environ,
                {
                    "COMPATIBLE_MODEL": "mock",
                    "COMPATIBLE_URL": f"http://127.0.0.1:{api.server_port}/v1/chat/completions",
                    "COMPATIBLE_API_KEY": "",
                },
            ),
        ):
            root = Path(t) / "joint"
            shutil.copytree(DEMOS / "joint", root)
            r = studio.plan(
                root,
                2,
                {"provider": "compatible", "text": "Change tilt", "selected": "shade"},
            )
            self.addCleanup(studio.remove, r["token"])
            self.assertEqual(len(api.requests), 2)
            self.assertIn(
                "forbidden surface", api.requests[1]["messages"][0]["content"]
            )
            self.assertEqual(len(studio.history(root)), 2)
            pending = studio.pending[r["token"]]
            self.assertEqual(pending["spec"]["params"]["tilt"], -86)
            execute_scene(root, "set", {"elbow": 98}, 2, engine)
            with self.assertRaisesRegex(ValueError, "Stale"):
                execute_scene(root, "publish", pending, 3, engine)
            self.assertEqual(len(studio.history(root)), 3)

    def test_local(self):
        spec = json.loads((HERE / "examples/joint.json").read_text())
        doc, _, _ = propose("local", "Создай корпус 320×210 мм", spec, "shade")
        self.assertEqual(doc["objects"]["case"]["shape"], ["box", 0.32, 0.21, 0.08])
        with self.assertRaises(ValueError):
            propose("local", "???", spec, "shade")
