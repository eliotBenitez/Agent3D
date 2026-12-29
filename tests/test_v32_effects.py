"""Release 3.2 SDK, stdio MCP and native simulation/geometry checks."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d import Scene, native_photo
from agent3d.glb_tools import extract_mesh_zup, read_glb

PLANE = {
    "verts": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
    "faces": [[0, 1, 2], [0, 2, 3]],
    "uvs": [[0, 0], [1, 0], [1, 1], [0, 1]],
}
DOC = {
    "mode": "solid",
    "params": {},
    "objects": {
        "body": {"shape": ["box", 1, 1, 1], "at": [0, 0, 0.5]},
    },
}


class EffectsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = Scene(self.root)
        self.addCleanup(self.scene.close)

    def test_guides_interpolation_groom_and_snapshot(self):
        h = self.scene.hair("mane", seed=4)
        h.set_guides([[[x, 0, 0], [x, 0, 1], [x, 0, 2]] for x in (0, 1)])
        h.interpolate([[0.2, 0, 0], [0.8, 0, 0]], clump=1)
        np.testing.assert_allclose(h.points[:, -1], h.guides[:, -1])
        roots = h.points[:, 0].copy()
        h.groom(comb=[0, 0.2, 0], trim=0.5)
        np.testing.assert_allclose(h.points[:, -1, 2], 1, atol=1e-6)
        for option in ("clump", "curl", "frizz", "roughness"):
            before = h.points.copy()
            h.groom(**{option: 0.2})
            self.assertFalse(np.allclose(before, h.points), option)
            np.testing.assert_allclose(roots, h.points[:, 0])
        h.save()
        clone = self.scene.hair("mane", load=True)
        for obj in (clone, h):
            obj.groom(frizz=0.02)
        np.testing.assert_array_equal(clone.points, h.points)

    def test_evaluated_emitter_world_space(self):
        from agent3d.bmesh import BMesh

        self.scene.meshes.new("cube", bmesh=BMesh.create_cube((1, 1, 1)))
        obj = self.scene.objects.new("emitter", data_name="cube", location=[4, 0, 0])
        h = self.scene.hair().fur(obj, 50)
        self.assertTrue((abs(h.points[:, 0, 0] - 4) <= 0.501).all())
        before = h.points.copy()
        h.groom(clump=0.5)
        self.assertFalse(np.allclose(before, h.points))

    def test_surface_maps_and_procedural_forms(self):
        h = self.scene.hair().fur(PLANE, 2000, length=1, density_map=[[1, 0]], length_map=[[0.2], [0.7]])
        self.assertTrue((h.points[:, 0, 0] < 0.5).all())
        np.testing.assert_allclose(h.points[:, -1, 2], np.where(h.points[:, 0, 1] < 0.5, 0.2, 0.7))
        self.scene.apply(DOC)
        h.fur("body", 100, length=0.2)
        self.assertTrue((np.linalg.norm(h.points[:, -1] - [0, 0, 0.5], axis=1) > 0.69).all())
        self.assertEqual(h.feather(pairs=8).summary()["strands"], 17)
        self.assertEqual(h.fibers(30).points.shape, (30, 6, 3))

    def test_pinned_dynamics_and_collision(self):
        h = self.scene.hair().set_guides([[[0, 0, 1], [0, 0, 0.5], [0, 0, 0]]])
        h.step(steps=12, wind=[1, 0, 0], floor=0.06, spheres=[([0, 0, 0.5], 0.1)])
        np.testing.assert_array_equal(h.points[0, 0], [0, 0, 1])
        self.assertGreaterEqual(h.points[:, 1:, 2].min(), 0.06)
        self.assertGreaterEqual(np.linalg.norm(h.points[0, 1] - [0, 0, 0.5]), 0.1)
        self.assertGreater(np.linalg.norm(h.velocity), 0)

    def test_particle_distributions_boids_and_instances(self):
        self.scene.apply(DOC)
        p = self.scene.particles("snow", seed=13)
        p.emit(32, distribution="surface", source="body", normal_speed=1)
        np.testing.assert_allclose(np.linalg.norm(p.velocity, axis=1), 1)
        gltf, buf = read_glb(p.export_instances("body"))
        self.assertEqual(len(gltf["nodes"]), 32)
        self.assertEqual(len(gltf["meshes"]), 1)
        for i in range(32):
            np.testing.assert_allclose(extract_mesh_zup(gltf, buf, i)["origin"], p.positions[i])
        q = self.scene.particles()
        q.emit(2, distribution="sphere")
        self.assertTrue((np.linalg.norm(q.positions, axis=1) < 1).all())
        before = np.linalg.norm(q.positions[0] - q.positions[1])
        q.step(dt=0.1, gravity=[0] * 3, boids={"radius": 4, "separation": 0})
        self.assertLess(np.linalg.norm(q.positions[0] - q.positions[1]), before)

    def test_forces_events_trails_and_continuation(self):
        p = self.scene.particles()
        event = p.emit(1, origin=[1, 0, 0.01], velocity=[0, 0, -1], lifetime=0.2)
        self.assertEqual(event["events"], [{"type": "birth", "count": 1}])
        p.step(dt=0.1, floor=0, vortex=1, attraction=2, wind=[1, 0, 0], trail=4)
        self.assertEqual(p.events[0][0], "collision")
        self.assertGreater(p.velocity[0, 2], 0)
        expected_x = 0.1 * (1 - 2 / np.hypot(1, 0.01))
        np.testing.assert_allclose(p.velocity[0, :2], [expected_x, 0.1], atol=1e-8)
        p.emit(1, lifetime=1, origin=[1, 0, 0])
        p.step(dt=0.1, gravity=[0] * 3, attraction=-1, trail=4)
        self.assertGreater(p.velocity[0, 0], 0)
        self.assertEqual(p.events[0][0], "death")
        self.assertEqual(p.events[0][1].tolist(), [0])
        self.assertEqual(p.trails.shape, (1, 3, 3))
        p.save_trails("streak")
        np.testing.assert_array_equal(self.scene.hair("streak", load=True).points, p.trails)
        p.save()
        restored = self.scene.particles(load=True)
        for obj in (restored, p):
            obj.step(steps=4, turbulence=0.2, drag=0.1, trail=4)
        np.testing.assert_array_equal(restored.positions, p.positions)
        np.testing.assert_array_equal(restored.trails, p.trails)

    def test_trim_uneven_spacing_and_lifetime_boundary(self):
        h = self.scene.hair().set_guides([[[0, 0, i] for i in [0, 9, 9.5, 10]]])
        h.groom(trim=0.6)
        np.testing.assert_allclose(h.points[0, :, 2], [0, 2, 4, 6])
        h.interpolate([[1, 2, 0]])
        np.testing.assert_allclose(h.points[0, -1], [1, 2, 6])
        p = self.scene.particles()
        p.emit(3, lifetime=1.0)
        self.assertEqual(p.step(steps=60)["alive"], 0)

    def test_invalid_and_empty(self):
        with self.assertRaises(ValueError):
            self.scene.hair().fur(PLANE, 4, density_map=[[0]])
        with self.assertRaises(ValueError):
            self.scene.hair().set_guides([[[0] * 3] * 2])
        with self.assertRaises(ValueError):
            self.scene.particles().emit(1, distribution="invalid")
        with self.assertRaises(ValueError):
            self.scene.particles().step(backend="typo")
        self.assertEqual(self.scene.particles().step()["alive"], 0)

    @unittest.skipUnless(os.getenv("AGENT3D_TEST_VULKAN") == "1", "Requires physical Vulkan GPU")
    def test_physical_gpu_and_millions(self):
        count = int(os.getenv("AGENT3D_PARTICLE_COUNT", "2000000"))
        cpu, gpu = (self.scene.particles(seed=42) for _ in range(2))
        for system, backend in ((cpu, "cpu"), (gpu, "gpu")):
            system.emit(count, distribution="box", spread=0.3)
            system.step(
                backend=backend,
                wind=[0.1, 0.2, 0],
                attraction=-0.4,
                vortex=0.7,
                turbulence=0.2,
                floor=0,
                drag=0.1,
            )
        self.assertIn("AGENT3D_GPU_DEVICE:", gpu.device)
        np.testing.assert_allclose(gpu.positions, cpu.positions, atol=2e-6)
        np.testing.assert_allclose(gpu.velocity, cpu.velocity, atol=2e-6)
        np.testing.assert_array_equal(gpu.events[0][1], cpu.events[0][1])

    @unittest.skipUnless(
        sys.platform == "linux"
        and shutil.which("g++")
        and Path("/usr/include/embree4/rtcore.h").exists()
        and Path("/usr/include/OpenImageDenoise/oidn.hpp").exists(),
        "Native SDK required",
    )
    def test_native_fiber_intersection_and_scattering(self):
        self.scene.apply(DOC)
        count = int(os.getenv("AGENT3D_STRAND_COUNT", "100"))
        h = self.scene.hair("mane").fur(PLANE, count, segments=2)
        h.points[:, :, 2] += 3
        h.material([0.8, 0.2, 0.05], radius=0.0001).save()
        glb = self.root / "assembly-001.glb"
        cfg, _ = native_photo._build_v2_config(glb, {"hair": ["mane"]}, self.root)
        exe = self.root / "probe"
        cmd, _ = native_photo._compile_command(Path(__file__).with_name("hair_probe.cpp"), exe)
        cmd[1:1] = ["-I", str(Path(native_photo.__file__).parent)]
        cmd.remove("-O3")
        subprocess.run(cmd, check=True)
        with tempfile.TemporaryFile() as stream:
            native_photo._write_scene(stream, glb, DOC, None)
            stream.seek(0)
            subprocess.run(
                [exe, str(count * 2)],
                stdin=stream,
                check=True,
                timeout=90,
                env=dict(os.environ, AGENT3D_V2_CONFIG=str(cfg)),
            )

    def test_stdio_mcp_persistence(self):
        async def run():
            params = StdioServerParameters(
                command=sys.executable, args=["-m", "agent3d.server", str(self.root)]
            )
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                for name in ("scene.hair", "scene.particles"):
                    reply = await client.call_tool("discover", {"operation": "schema", "name": name})
                    self.assertFalse(reply.is_error, reply.content)
                    self.assertIn(name, reply.content[0].text)
                for code in (
                    "h=scene.hair('coat').fibers(20); h.save(); p=scene.particles(); p.emit(10); p.save()",
                    "result=[scene.hair('coat',load=True).summary()['strands'],scene.particles(load=True).step()['alive']]",
                ):
                    reply = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(reply.is_error, reply.content)
                self.assertEqual(json.loads(reply.content[0].text)["result"], [20, 10])

        asyncio.run(run())
