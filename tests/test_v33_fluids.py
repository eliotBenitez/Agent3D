"""Section 21 checks without image rendering."""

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
import trimesh
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d import Scene, native_photo
from agent3d.fluid import AXES, _project
from agent3d.openvdb_native import is_available, sample_vdb_world


class FluidTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = Scene(self.root)
        self.addCleanup(self.scene.close)

    def pool(self, **kw):
        return self.scene.fluid(resolution=[16, 16, 20], cell=0.1, **kw).emit_liquid([0.8, 0.8, 1], [0.6] * 3)

    def test_domain_validation(self):
        for bad in (0, 129, [1, 3], [-1, 4, 8]):
            with self.assertRaises(ValueError):
                self.scene.fluid(resolution=bad)
        with self.assertRaises(ValueError):
            self.scene.fluid("../pool")
        f = self.pool()
        for call in (
            lambda: f.emit_liquid([0, 0, 0], [1] * 3),
            lambda: f.step(dt=-1),
            lambda: f.step(surface_tension=-0.2),
            lambda: f.emit_gas([0.5] * 3, [0.1] * 3, fuel=-1),
            lambda: f.material(density="xyz"),
            lambda: f.load_frame(-1),
        ):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(f.frame, 0)
        self.assertFalse(f.path.exists())

    def test_pressure_projection(self):
        rng = np.random.default_rng(4)
        shape = np.array([9, 10, 11])
        for free in (False, True):
            faces = [rng.normal(size=shape + a) for a in AXES]
            wet = np.zeros(shape, bool)
            wet[2:7, 3:8, 3:8] = True
            _project(faces, wet if free else None)
            div = sum(np.diff(f, axis=i) for i, f in enumerate(faces))
            self.assertLess(np.abs(div[wet]).max(), 0.002 if free else 1e-10)
            for i, f in enumerate(faces):
                self.assertFalse(np.moveaxis(f, i, 0)[[0, -1]].any())

    def test_flip_gravity_walls_volume_and_surface(self):
        f = self.pool()
        n = len(f.positions)
        f.step(steps=5)
        self.assertLess(f.positions[:, 2].mean(), 0.98)
        self.assertAlmostEqual(f.volume.sum() * f.cell**3, 0.216, places=5)
        mesh = f.surface()
        m = trimesh.Trimesh(mesh["verts"], mesh["faces"])
        self.assertTrue(m.is_volume)
        self.assertAlmostEqual(m.volume, 0.216, delta=0.05)
        f.step(steps=30)
        self.assertEqual(len(f.positions), n)
        self.assertTrue((f.positions >= f.origin).all() and (f.positions <= f.upper).all())
        self.assertLess(f.positions[:, 2].mean(), 0.5)

    def test_viscosity_tension_and_flip_blend(self):
        def liquid(**kw):
            f = self.pool()
            f.velocity[:, 0] = np.sign(f.positions[:, 2] - 1)
            f.step(dt=0.01, gravity=[0] * 3, **kw)
            return f.velocity

        pic = liquid(flip=0)
        self.assertLess(np.linalg.norm(liquid(flip=0, viscosity=0.5)), np.linalg.norm(pic))
        self.assertFalse(np.allclose(pic, liquid(flip=1)))
        f = self.pool()
        f.step(gravity=[0] * 3, surface_tension=0.05)
        self.assertGreater(np.linalg.norm(f.velocity), 0)
        self.assertLess(np.linalg.norm(f.velocity.mean(0)), 1e-6)

    def test_foam_spray_lifecycle(self):
        f = self.pool()
        f.velocity[:, 2] = -2
        f.step(foam=100, spray=100)
        self.assertGreater(len(f.foam), 0)
        self.assertGreater(len(f.spray), 0)
        self.assertGreater(f.spray[:, 5].mean(), f.foam[:, 5].mean())
        bubbles = f.secondary("foam", "bubbles")
        bubbles.save()
        clone = self.scene.particles("bubbles", load=True)
        np.testing.assert_allclose(clone.positions, f.foam[:, :3])
        np.testing.assert_allclose(clone.lifetime, f.foam[:, 6])
        f.foam[:, 6] = f.spray[:, 6] = 0.001
        f.step()
        self.assertEqual((len(f.foam), len(f.spray)), (0, 0))

    def test_combustion_ignition_cooling(self):
        f = self.scene.fluid(resolution=10, cell=0.1)
        f.emit_gas([0.5] * 3, [0.2] * 3, temperature=0.2, fuel=0.5, density=0)
        f.step(dt=0.1, buoyancy=0)
        self.assertEqual(f.flame.sum(), 0)
        self.assertLess(f.temperature.max(), 0.2)
        f.temperature[f.fuel > 0] = 1
        f.step(dt=0.1, buoyancy=0, cooling=0, dissipation=0, burn_rate=2)
        self.assertAlmostEqual(float(f.fuel.max()), 0.3)
        self.assertAlmostEqual(float(f.temperature.max()), 1.4)
        self.assertAlmostEqual(float(f.density.max()), 0.08)
        self.assertEqual(float(f.flame.max()), 2)
        f.step(dt=0.1, steps=4, buoyancy=0, burn_rate=2)
        self.assertEqual(f.fuel.sum(), 0)
        self.assertEqual(f.flame.sum(), 0)

    def test_smoke_buoyancy_and_turbulence(self):
        def plume(noise):
            f = self.scene.fluid(resolution=16, cell=0.1)
            f.emit_gas([0.8, 0.8, 0.4], [0.4] * 3, temperature=2)
            f.step(steps=12, buoyancy=4, turbulence=noise)
            return f

        f = plume(0)
        z = (np.arange(16) + 0.5) * 0.1
        self.assertGreater((f.density * z).sum() / f.density.sum(), 0.42)
        self.assertFalse(np.allclose(f.density, plume(0.5).density))

    def test_cached_resume_and_rng(self):
        f = self.pool(seed=7)
        f.emit_gas([0.3] * 3, [0.2] * 3, temperature=1, fuel=0.7)
        f.velocity[:, 2] = -1
        opts = {"turbulence": 0.3, "spray": 15, "foam": 20}
        f.step(steps=4, cache=True, **opts)
        f.save()
        clone = self.scene.fluid(frame=2)
        clone.step(steps=2, **opts)
        saved = self.scene.fluid(load=True)
        for key in f.fields:
            np.testing.assert_array_equal(getattr(f, key), getattr(clone, key))
            np.testing.assert_array_equal(getattr(f, key), getattr(saved, key))

    @unittest.skipUnless(is_available(), "OpenVDB required")
    def test_vdb_tiled_grid_and_origin(self):
        f = self.scene.fluid(resolution=12, origin=[-1, 2, 0], cell=0.125)
        f.temperature[:8, :8, :8] = 2
        f.temperature[9, 8, 7] = 0.5
        path = f.export_vdb(self.root / "heat.vdb", "temperature")
        self.assertEqual(Path(path).read_bytes()[:8], b" BDV\x00\x00\x00\x00")
        expected = f.temperature.copy()
        f.temperature.fill(0)
        f.import_vdb(path, "temperature")
        np.testing.assert_array_equal(f.temperature, expected)
        xyz = f.origin + (np.array([9, 8, 7]) + 0.5) * f.cell
        self.assertAlmostEqual(float(sample_vdb_world(path, [xyz], grid_name="temperature")[0]), 0.5)
        with self.assertRaises(RuntimeError):
            f.import_vdb(path, "density")
        with self.assertRaises(ValueError):
            self.scene.fluid().import_vdb(path, "temperature")

    @unittest.skipUnless(
        shutil.which("g++")
        and Path("/usr/include/embree4/rtcore.h").exists()
        and Path("/usr/include/OpenImageDenoise/oidn.hpp").exists(),
        "Native SDK required",
    )
    def test_volume_material_native(self):
        self.scene.apply({"mode": "solid", "params": {}, "objects": {"body": {"shape": ["box", 1, 1, 1]}}})
        f = self.scene.fluid("fire", resolution=[8, 9, 10], origin=[-1, 0, 0], cell=0.5)
        f.density[0, 1, 2] = 2
        f.temperature[0, 1, 2] = 3
        material = f.material(emission="temperature", color=[1, 0.5, 0], strength=2, sigma_t=2)
        folder = self.root / "volume files"
        folder.mkdir()
        cfg, _ = native_photo._build_v2_config(
            self.root / "assembly-001.glb", {"volumes": [material]}, folder
        )
        exe = self.root / "probe"
        cmd, _ = native_photo._compile_command(Path(__file__).with_name("fluid_probe.cpp"), exe)
        cmd[1:1] = ["-I", str(Path(native_photo.__file__).parent)]
        cmd.remove("-O3")
        subprocess.run(cmd, check=True)
        subprocess.run([exe], check=True, env=dict(os.environ, AGENT3D_V2_CONFIG=str(cfg)))

    def test_stdio_discover_and_resume(self):
        async def run():
            params = StdioServerParameters(
                command=sys.executable, args=["-m", "agent3d.server", str(self.root)]
            )
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                reply = await client.call_tool("discover", {"operation": "schema", "name": "scene.fluid"})
                self.assertIn("scene.fluid", reply.content[0].text)
                for code in (
                    "f=scene.fluid('pool',resolution=12,cell=.1); f.emit_liquid([.6]*3,[.4]*3); f.emit_gas([.3]*3,[.2]*3,temperature=1,fuel=1); result=f.step(cache=True)",
                    "f=scene.fluid('pool',frame=1); result=[f.summary(),len(f.surface()['faces']),f.material()]",
                ):
                    reply = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(reply.is_error, reply.content)
                state, count, mat = json.loads(reply.content[0].text)["result"]
                self.assertEqual(state["liquid"], 512)
                self.assertGreater(state["flame"], 0)
                self.assertGreater(count, 0)
                self.assertEqual(mat["fluid"], "pool")

        asyncio.run(run())
