"""Unit and integration tests for Studio 2.1 features:
- Expanded PBR material & studio lighting presets
- Procedural asset library (add_asset)
- Pluggable mesh generator gateway (generate_mesh -> import_mesh)
- GET /api/presets endpoint
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent3d import DEMOS
from agent3d.assembly import Engine, execute_scene
from agent3d.assets import ASSET_LIBRARY, list_assets
from agent3d.materials import MATERIAL_PRESETS, SCENE_PRESETS, list_presets, render_photo
from agent3d.mesh_gateway import _make_faceted_prism_obj

NEW_MATERIAL_PRESETS = (
    "anodized_black",
    "titanium",
    "frosted_glass",
    "carbon_fiber",
    "matte_plastic",
    "velvet",
    "terracotta",
    "obsidian",
    "emissive_cyan",
)
NEW_SCENE_PRESETS = ("product_white", "cyberpunk", "gallery")


class _MockMeshGenServer:
    """Loopback HTTP server mimicking an external text-to-3D mesh generator."""

    def __init__(self, obj_bytes: bytes, glb_bytes: bytes):
        self.obj_bytes = obj_bytes
        self.glb_bytes = glb_bytes
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url = ""

    def __enter__(self) -> "_MockMeshGenServer":
        obj_bytes = self.obj_bytes
        glb_bytes = self.glb_bytes

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                fmt = req.get("format", "obj")
                data = glb_bytes if fmt == "glb" else obj_bytes
                resp = {
                    "format": fmt,
                    "filename": f"mock_gen.{fmt}",
                    "content_base64": base64.b64encode(data).decode("ascii"),
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/generate"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        if self._server:
            self._server.shutdown()
            self._server.server_close()


class TestStudioFeatures(unittest.TestCase):
    def test_new_material_and_scene_presets_compile_and_render(self):
        catalog = list_presets()
        for mp in NEW_MATERIAL_PRESETS:
            self.assertIn(mp, MATERIAL_PRESETS)
            self.assertIn(mp, catalog["materials"])
        for sp in NEW_SCENE_PRESETS:
            self.assertIn(sp, SCENE_PRESETS)
            self.assertIn(sp, catalog["scenes"])

        engine = Engine()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                objects = {}
                for idx, mp in enumerate(NEW_MATERIAL_PRESETS):
                    objects[f"item_{idx}"] = {
                        "shape": ["box", 0.08, 0.08, 0.08],
                        "at": [(idx - 4) * 0.14, 0.0, 0.04],
                        "material": {"preset": mp},
                    }
                doc = {"mode": "solid", "params": {}, "objects": objects}
                res = execute_scene(root, "apply", doc, 0, engine)
                self.assertEqual(res["revision"], 1)

                rev = 1
                for sp in NEW_SCENE_PRESETS:
                    res = execute_scene(root, "material", {"scene_preset": sp}, rev, engine)
                    rev = res["revision"]

                hist = json.loads((root / "assembly.json").read_text())
                final_doc = hist[-1]["spec"]
                png = root / "gallery.png"
                info = render_photo(final_doc, png, size="320x240", spp=4)
                self.assertGreater(info["bytes"], 500)
        finally:
            engine.close()

    def test_asset_library_add_and_rollback(self):
        assets = list_assets()
        self.assertEqual(len(assets), len(ASSET_LIBRARY))
        engine = Engine()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                base_doc = {
                    "mode": "solid",
                    "params": {},
                    "objects": {
                        "origin_pad": {
                            "shape": ["box", 0.1, 0.1, 0.02],
                            "at": [0.0, 0.0, -0.05],
                        }
                    },
                }
                res = execute_scene(root, "apply", base_doc, 0, engine)
                rev = res["revision"]
                for i, asset_key in enumerate(ASSET_LIBRARY):
                    res = execute_scene(
                        root,
                        "add_asset",
                        {
                            "asset": asset_key,
                            "id": f"lib_{i}",
                            "at": [i * 1.5, 0.0, 0.0],
                        },
                        rev,
                        engine,
                    )
                    rev = res["revision"]
                    self.assertIn(f"lib_{i}", res["geometry"])

                rb = execute_scene(root, "rollback", None, rev, engine)
                self.assertEqual(rb["revision"], rev + 1)
                self.assertNotIn(f"lib_{len(ASSET_LIBRARY) - 1}", rb["geometry"])
        finally:
            engine.close()

    def test_generate_mesh_procedural_and_http_mock(self):
        engine = Engine()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                base_doc = {
                    "mode": "solid",
                    "params": {},
                    "objects": {
                        "floor": {"shape": ["box", 0.6, 0.6, 0.04], "at": [0.0, 0.0, -0.02]},
                    },
                }
                res = execute_scene(root, "apply", base_doc, 0, engine)
                self.assertEqual(res["revision"], 1)

                # 1. Offline procedural generator -> OBJ -> import_mesh -> verified GLB revision
                res2 = execute_scene(
                    root,
                    "generate_mesh",
                    {
                        "prompt": "керамическая ваза",
                        "provider": "procedural",
                        "id": "proc_vase",
                        "at": [-0.15, 0.0, 0.0],
                        "material": {"preset": "terracotta"},
                    },
                    1,
                    engine,
                )
                self.assertEqual(res2["revision"], 2)
                self.assertIn("proc_vase", res2["geometry"])
                self.assertEqual(res2["generated_mesh"]["provider"], "procedural")

                # 2. Loopback HTTP generator returning OBJ and GLB
                sample_obj = _make_faceted_prism_obj(6, 0.06, 0.04, 0.14)
                sample_glb = (root / res["file"]).read_bytes()
                with _MockMeshGenServer(sample_obj, sample_glb) as srv:
                    old_url = os.environ.get("MESH_GEN_URL")
                    os.environ["MESH_GEN_URL"] = srv.url
                    try:
                        res3 = execute_scene(
                            root,
                            "generate_mesh",
                            {
                                "prompt": "hex crystal",
                                "provider": "http",
                                "format": "obj",
                                "id": "http_obj",
                                "at": [0.15, 0.0, 0.0],
                            },
                            2,
                            engine,
                        )
                        self.assertEqual(res3["revision"], 3)
                        self.assertIn("http_obj", res3["geometry"])

                        res4 = execute_scene(
                            root,
                            "generate_mesh",
                            {
                                "prompt": "mock glb prop",
                                "provider": "auto",
                                "format": "glb",
                                "id": "http_glb",
                                "at": [0.0, 0.25, 0.0],
                                "scale": 0.4,
                            },
                            3,
                            engine,
                        )
                        self.assertEqual(res4["revision"], 4)
                        self.assertIn("http_glb", res4["geometry"])
                    finally:
                        if old_url is None:
                            os.environ.pop("MESH_GEN_URL", None)
                        else:
                            os.environ["MESH_GEN_URL"] = old_url
        finally:
            engine.close()

    def test_studio_api_presets_endpoint(self):
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "agent3d.studio",
                "--no-browser",
                "--port",
                "0",
                str(DEMOS / "joint"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            url = proc.stdout.readline().strip()
            self.assertTrue(url.startswith("http://127.0.0.1:"), url)
            with urllib.request.urlopen(url + "api/presets", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
            self.assertIn("anodized_black", data["materials"])
            self.assertIn("product_white", data["scenes"])
            self.assertGreaterEqual(len(data["assets"]), 8)
            self.assertGreaterEqual(len(data["mesh_generators"]), 2)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
