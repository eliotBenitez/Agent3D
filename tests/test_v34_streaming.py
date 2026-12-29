"""Section 25 persistence, camera, cache, GLB and MCP checks."""

import asyncio
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

from agent3d import Scene
from agent3d.glb_tools import read_glb
from agent3d.io_exchange import import_scene

CAM = {"at": [0, 0, 0], "look": [0, 1, 0], "aspect": 1, "fov": 60, "far": 500}
PLANE = {
    "verts": [[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]],
    "faces": [[0, 1, 2], [0, 2, 3]],
    "uvs": [[0, 0], [1, 0], [1, 1], [0, 1]],
}


class StreamingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = Scene(self.root)
        self.addCleanup(self.scene.close)
        self.w = self.scene.streaming("city")
        box = trimesh.creation.box()
        self.w.prototype("box", {"verts": box.vertices, "faces": box.faces})

    def test_partition_load_and_snapshot(self):
        pts = np.column_stack([np.arange(10000), np.full(10000, 10), np.zeros(10000)])
        self.w.put("strip", {"box": pts})
        self.assertEqual(self.w.summary()["pages"], 4)
        stats = self.w.view(**CAM)
        self.assertEqual(stats["pages_read"], 1)
        self.assertEqual(stats["instances"], 7)
        stream = self.w.stream(**dict(CAM, at=[5000, -10000, 0], look=[5000, 0, 0], far=20000))
        first = next(stream)
        self.scene.streaming("city").put("strip", {"box": [[0, 1, 0]]}, expected=1)
        self.assertEqual(len(first["transforms"]) + sum(len(b["transforms"]) for b in stream), 10000)
        self.assertEqual(self.w.view(**CAM)["instances"], 1)

    def test_conservative_culling(self):
        self.w.put("main", {"box": [[0, 10, 0], [4, 10, 0], [0, -4, 0], [0, 501, 0], [8, 10, 0], [0, 2, 0]]})
        self.assertEqual(self.w.view(**CAM)["instances"], 3)
        visible = list(self.w.stream(**CAM, occluders=[([-1, 4, -1], [1, 5, 1])]))
        np.testing.assert_equal(visible[0]["transforms"][:, :3], [[4, 10, 0], [0, 2, 0]])
        # Partial coverage must not discard an entire box.
        self.assertEqual(self.w.view(**CAM, occluders=[([0, 4, -1], [1, 5, 1])])["instances"], 3)

    def test_lod_hlod_and_proxy(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        spec = self.w.prototype("orb", {"verts": mesh.vertices, "faces": mesh.faces})
        self.w.put("test", {"orb": [[0, 5, 0], [0, 70, 0], [0, 400, 0]]})
        batches = list(self.w.stream(**CAM))
        self.assertEqual(len(batches), len(spec["levels"]))
        self.assertEqual(len(batches[-1]["faces"]), 12)
        self.assertEqual(self.w.view(**CAM, lod=False)["triangles"], 3 * len(mesh.faces))
        self.w.put("test", {"orb": [[0, 400, 0], [3, 400, 0]]}, expected=1)
        stats = self.w.view(**CAM, hlod_px=12)
        self.assertEqual((stats["pages_read"], stats["hlod"], stats["triangles"]), (0, 1, 12))

    def test_nested_shared_buffers(self):
        self.w.group("pair", {"box": [[0, 0, 0], [1, 0, 0, 0.5]]})
        self.w.group("stack", {"pair": [[0, 0, 0, 2], [0, 0, 4]]})
        self.w.put("rack", {"stack": [[0, 20, 0, 2]]})
        batches = list(self.w.stream(**CAM, lod=False))
        self.assertEqual(len(batches), 4)
        self.assertTrue(all(np.shares_memory(b["verts"], batches[0]["verts"]) for b in batches))
        np.testing.assert_allclose(
            np.vstack([b["transforms"] for b in batches]),
            [[0, 20, 0, 4], [4, 20, 0, 2], [0, 20, 8, 2], [2, 20, 8, 1]],
        )
        path = self.root / "stack.glb"
        self.w.export_view(path, **CAM)
        doc, _ = read_glb(path)
        self.assertEqual(len(doc["meshes"]), 1)
        scene = import_scene(path)
        self.assertEqual(sum(len(n.instances) for n in scene.nodes.values()), 4)

    def test_mips_eviction_and_view_export(self):
        path = self.root / "texture.png"
        Image.fromarray(np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(path)
        self.w.prototype("poster", PLANE, texture=path)
        self.w.put("boards", {"poster": [[0, 10, 0]]})
        self.w.view(**CAM)
        # Fill the cache exactly, independent of the platform PNG compressor.
        w = self.scene.streaming("city", budget_mb=self.w.resident / 1024**2)
        batch = next(w.stream(**CAM))
        self.assertEqual(batch["mip"], 0)
        self.w.put("boards", {"poster": [[0, 200, 0]]}, expected=1)
        out = self.root / "boards.glb"
        stats = w.export_view(out, **CAM)
        self.assertGreater(stats["evictions"], 0)
        doc, buf = read_glb(out)
        view = doc["bufferViews"][doc["images"][0]["bufferView"]]
        with Image.open(io.BytesIO(buf[view["byteOffset"] :][: view["byteLength"]])) as image:
            self.assertEqual(image.size, (16, 16))
        self.assertLessEqual(w.resident, w.budget)
        self.assertEqual(w.view(**CAM)["read_bytes"], 32)
        with self.assertRaises(MemoryError):
            self.scene.streaming("city", budget_mb=0.00001).view(**CAM)

    def test_revision_conflict_rollback_and_incremental_glb(self):
        for name in ("left", "right"):
            self.w.put(name, {"box": [[0, 10, 0]]})
        result = self.w.compile()
        self.assertEqual(result["rebuilt"], ["left", "right"])
        manifest = Path(result["manifest"])
        path = manifest.parent / "right.1.glb"
        before = path.stat().st_mtime_ns
        other = self.scene.streaming("city")
        state = other.region("left")
        with self.assertRaises(ValueError):
            self.w.put("left", {"box": [[0, 7, 0]], "unknown": [[0, 0, 1]]}, expected=1)
        self.assertEqual(other.region("left"), state)
        state["placements"]["box"][0][1] = 3
        self.w.put("left", state["placements"], expected=state["revision"])
        with self.assertRaisesRegex(ValueError, "Stale region"):
            other.put("left", {}, expected=1)
        self.assertEqual(other.compile()["rebuilt"], ["left"])
        self.assertEqual(path.stat().st_mtime_ns, before)
        self.assertEqual(self.w.compile()["rebuilt"], [])
        self.w.put("left", {}, expected=2)
        self.w.compile()
        self.assertEqual(list(json.loads(manifest.read_text())["regions"]), ["right"])
        self.assertEqual(self.w.view(**CAM)["instances"], 1)

    def test_precision_and_reopen(self):
        base = np.array([6380000.0, -22000000.0, 8000000.0])
        self.w.put("earth", {"box": [base + [0.001, 5, 0], base + [0.002, 5, 0]]})
        world = self.scene.streaming("city")
        rows = next(world.stream(at=base, look=base + [0, 1, 0]))["transforms"]
        np.testing.assert_allclose(rows[:, 0], [0.001, 0.002], atol=1e-8)
        manifest = Path(world.compile()["manifest"])
        entry = json.loads(manifest.read_text())["regions"]["earth"]
        tile = import_scene(manifest.parent / entry["file"])
        instances = next(iter(tile.nodes.values())).instances
        self.assertAlmostEqual(instances[1].translation[0] - instances[0].translation[0], 0.001, places=7)

    def test_invalid_inputs(self):
        for call in (
            lambda: self.scene.streaming("../world"),
            lambda: self.w.put("../region", {}),
            lambda: self.w.put("bad", {"box": [[0, 0, 1, -1]]}),
            lambda: self.w.put("bad", {"box": [[0, np.nan, 1]]}),
            lambda: self.w.group("dup", {"dup": [[0, 0, 0]]}),
            lambda: self.w.view(at=[0, 0, 0], look=[0, 0, 0]),
        ):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(self.w.summary()["instances"], 0)

    def test_stdio_mcp_across_calls(self):
        async def run():
            params = StdioServerParameters(
                command=sys.executable, args=["-m", "agent3d.server", str(self.root)]
            )
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                reply = await client.call_tool("discover", {"operation": "schema", "name": "scene.streaming"})
                self.assertIn("scene.streaming", reply.content[0].text)
                for code in (
                    f"w=scene.streaming('demo'); w.prototype('flag',{PLANE!r}); result=w.put('south',{{'flag':[[0,5,0]]}})",
                    f"w=scene.streaming('demo'); result=[w.view(**{CAM!r}),w.compile()]",
                ):
                    reply = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(reply.is_error, reply.content)
                view, build = json.loads(reply.content[0].text)["result"]
                self.assertEqual(view["triangles"], 2)
                self.assertEqual(build["rebuilt"], ["south"])

        asyncio.run(run())
