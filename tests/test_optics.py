"""Measure optical paths with known targets in tiny, synthetic GLBs."""

import math
import shutil
import tempfile
import unittest
from ctypes.util import find_library
from pathlib import Path

from PIL import Image, ImageStat

from agent3d.glb_tools import write_scene_glb
from agent3d.hybrid import render_blend_photo
from agent3d.mesh_stage import _MeshObj


def panel(name, y, emission, xmin=-12, xmax=12):
    return _MeshObj(
        "p_" + name,
        [(xmin, y, -10), (xmax, y, -10), (xmax, y, 10), (xmin, y, 10)],
        [(0, 1, 2), (0, 2, 3)],
        {
            "name": "m_" + name,
            "emissiveFactor": emission,
            "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0},
        },
    )


def slab(ior, absorption=None):
    extensions = {
        "KHR_materials_transmission": {"transmissionFactor": 1},
        "KHR_materials_ior": {"ior": ior},
    }
    if absorption:
        extensions["KHR_materials_volume"] = {
            "attenuationDistance": 1,
            "attenuationColor": absorption,
        }
    # Separate normals per face. The front and rear interfaces are at y=0,1.
    verts, faces = [], []
    for y in [0, 1]:
        pts = [(-12, y, -10), (12, y, -10), (12, y, 10), (-12, y, 10)]
        if y:
            pts.reverse()
        offset = len(verts)
        verts.extend(pts)
        faces.extend([(offset, offset + 1, offset + 2), (offset, offset + 2, offset + 3)])
    return _MeshObj(
        "p_slab",
        verts,
        faces,
        {
            "name": "m_slab",
            "extensions": extensions,
            "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0},
        },
    )


@unittest.skipUnless(
    shutil.which("g++") and find_library("embree4") and find_library("OpenImageDenoise"),
    "Optional CPU photo libraries unavailable",
)
class OpticsTests(unittest.TestCase):
    def render(self, objects, *, eye=None, target=None, mist=None, lights=None, spp=32, bias=0):
        scene = {
            "camera": {
                "at": eye or [0, -3, 0],
                "look": target or [0, 0, 0],
                "fov": 16,
                "exposure_bias": bias,
            },
            "render": {"engine": "agent3d"},
            "world": {"strength": 0, "mist": mist or {}},
            "lights": lights or [],
        }
        with tempfile.TemporaryDirectory() as td:
            model, output = Path(td) / "test.glb", Path(td) / "test.png"
            write_scene_glb(objects, model)
            render_blend_photo(model, {"scene": scene}, output, size="160x120", spp=spp)
            with Image.open(output) as bitmap:
                return bitmap.copy()

    def test_one_stop_matches_twice_the_radiance(self):
        half = self.render([panel("gray", 2, [0.1, 0.1, 0.1])], bias=1)
        full = self.render([panel("gray", 2, [0.2, 0.2, 0.2])])
        self.assertAlmostEqual(half.getpixel((80, 60))[0], full.getpixel((80, 60))[0], delta=2)

    def test_snell_displacement_through_parallel_interfaces(self):
        # At 45 degrees the central ray travels four metres horizontally in
        # air plus tan(asin(sin(45°)/n)) across the one-metre slab.
        for n in (1, 1.5, 2):
            x = 4 + math.tan(math.asin(math.sin(math.pi / 4) / n))
            frame = self.render(
                [
                    slab(n),
                    panel("left", 2, [1, 0, 0], xmax=x - 0.1),
                    panel("stripe", 2, [0, 1, 0], xmin=x - 0.1, xmax=x + 0.1),
                    panel("right", 2, [1, 0, 0], xmin=x + 0.1),
                ],
                target=[3, 0, 0],
            )
            self.assertGreater(frame.getpixel((80, 60))[1], 170)
            for column in (69, 91):
                self.assertGreater(frame.getpixel((column, 60))[0], 170)

    def test_total_internal_reflection_above_critical_angle(self):
        # Inside glass at 56 degrees, the rear face reflects the green screen.
        surfaces = [panel("green", 0.1, [0, 1, 0]), panel("red", 2, [1, 0, 0])]
        for n, channel in [(1.5, 1), (1, 0)]:
            frame = self.render([slab(n), *surfaces], eye=[0, 0.5, 0], target=[1.5, 1.5, 0])
            self.assertGreater(frame.getpixel((80, 60))[channel], 180)

    def test_volume_absorption(self):
        frame = self.render([slab(1, [0.02, 0.25, 1]), panel("white", 2, [1, 1, 1])])
        r, g, b = frame.getpixel((80, 60))
        self.assertLess(r, 50)
        self.assertGreater(g, r + 60)
        self.assertGreater(b, g + 45)

    def test_fog_scattering_tracks_light_shadow_and_anisotropy(self):
        # Black sky, a point light behind a two metre fog volume, no visible
        # light geometry. Only volume scattering can light the camera.
        backdrop = panel("black", -5, [0, 0, 0])
        lamp = {"kind": "point", "at": [0, 3, 0], "power": 90, "size": 0.05}

        def brightness(g, blocked=False, lights=True, density=0.16):
            objects = [backdrop]
            if blocked:
                objects.append(panel("screen", 1.5, [0, 0, 0]))
            frame = self.render(
                objects,
                lights=[lamp] if lights else [],
                spp=64,
                mist={
                    "center": [0, 0, 0],
                    "size": [8, 2, 8],
                    "density": density,
                    "color": "#ffffff",
                    "anisotropy": g,
                },
            )
            return ImageStat.Stat(frame.crop((60, 40, 100, 80))).mean[0]

        self.assertLess(brightness(0.6, lights=False), 1)
        self.assertLess(brightness(0.6, blocked=True), 1)
        self.assertLess(brightness(0.6, density=0), 1)
        isotropic = brightness(0)
        self.assertGreater(isotropic, 20)
        self.assertGreater(brightness(0.6), isotropic + 45)
        self.assertLess(brightness(-0.6), isotropic - 10)

    def test_scattered_light_can_turn_around_a_baffle(self):
        # The baffle blocks every straight connection from the central camera
        # rays to the lamp. Only additional scattering near its rim can light
        # those pixels. Extending it beyond the fog closes that route.
        def brightness(span):
            baffle = _MeshObj(
                "p_baffle",
                [(1, -span, -4), (1, span, -4), (1, span, 4), (1, -span, 4)],
                [(0, 1, 2), (0, 2, 3)],
                {
                    "name": "m_baffle",
                    "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 1},
                },
            )
            frame = self.render(
                [baffle],
                lights=[{"kind": "point", "at": [2, 0, 0], "power": 8000, "size": 0.05}],
                mist={"center": [0, 0, 0], "size": [8, 2, 6], "density": 0.2},
                spp=128,
            )
            return ImageStat.Stat(frame.crop((60, 40, 100, 80))).mean[0]

        self.assertLess(brightness(2), 1)
        self.assertGreater(brightness(0.7), 5)
