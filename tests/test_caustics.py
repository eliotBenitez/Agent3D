"""Measure light deposited below a dielectric, keeping it outside the camera frustum."""

import shutil
import tempfile
import unittest
from ctypes.util import find_library
from pathlib import Path

from PIL import Image, ImageStat

from agent3d.glb_tools import write_scene_glb
from agent3d.hybrid import render_blend_photo
from examples.caustics import glass_ball, plane


def screen(name, z, value):
    return plane(name, [(-3, -3, z), (3, -3, z), (3, 3, z), (-3, 3, z)], [value] * 3)


@unittest.skipUnless(
    shutil.which("g++") and find_library("embree4") and find_library("OpenImageDenoise"),
    "Optional CPU photo libraries unavailable",
)
class CausticTests(unittest.TestCase):
    def measure(self, ior=None, *, tint=None, kind="point", blocker=None, fog=False, lamp_x=0):
        objects = [screen("floor", 0, 0 if fog else 0.5)]
        if ior is not None:
            objects.append(glass_ball(height=1.1, radius=0.55, ior=ior, rings=40, tint=tint))
        if blocker:
            objects.append(screen("blocker", blocker, 0))
        scene = {
            "camera": {"at": [0, 0, 0.5], "look": [0, 0, 0], "fov": 90},
            "render": {"engine": "agent3d", "caustic_photons": 150000, "caustic_radius": 0.04},
            "world": {"strength": 0},
            "lights": [
                {
                    "kind": kind,
                    "at": [lamp_x, 0, 5],
                    "look": [0, 0, 0],
                    "power": 100 if kind == "point" else 25,
                    "size": 0.08,
                }
            ],
        }
        if fog:
            scene["world"]["mist"] = {"center": [0, 0, 0.25], "size": [3, 3, 0.5], "density": 0.2}
        with tempfile.TemporaryDirectory() as td:
            model, output = Path(td) / "test.glb", Path(td) / "test.png"
            write_scene_glb(objects, model)
            render_blend_photo(model, {"scene": scene}, output, size="160x120", spp=16)
            with Image.open(output) as frame:
                center = ImageStat.Stat(frame.crop((73, 53, 87, 67))).mean
                edge = ImageStat.Stat(frame.crop((116, 53, 130, 67))).mean
                return center, edge

    def test_index_matched_ball_keeps_direct_energy(self):
        for kind in ("point", "area"):
            clear, _ = self.measure(kind=kind)
            matched, _ = self.measure(1, kind=kind)
            self.assertGreater(clear[0], 30)
            self.assertAlmostEqual(matched[0], clear[0], delta=6)

    def test_refraction_concentrates_light_and_tints_the_focus(self):
        clear, _ = self.measure()
        center, edge = self.measure(1.5)
        self.assertGreater(center[0], clear[0] * 2)
        self.assertLess(edge[0], clear[0] * 0.75)
        tinted, _ = self.measure(1, tint=[0.02, 0.3, 1])
        self.assertLess(tinted[0], tinted[1] - 10)
        self.assertLess(tinted[1], tinted[2] - 10)

    def test_focus_moves_to_opposite_side_of_the_ball(self):
        # The ray through the centre hits the floor at x = 1.27 * 1.1 / (5 - 1.1)
        # or 43 pixels right of centre. Moving the lamp reverses that offset.
        center, right = self.measure(1.5, lamp_x=-1.27, kind="area")
        _, reversed_right = self.measure(1.5, lamp_x=1.27, kind="area")
        self.assertGreater(right[0], center[0] + 80)
        self.assertGreater(right[0], reversed_right[0] + 80)

    def test_occluders_before_and_after_the_ball(self):
        for z in (2, 0.53):
            center, _ = self.measure(1.5, blocker=z)
            self.assertLess(max(center), 2)

    def test_scattering_in_fog_below_glass(self):
        focused, _ = self.measure(1.5, fog=True)
        blocked, _ = self.measure(1.5, fog=True, blocker=2)
        self.assertGreater(focused[0], blocked[0] + 15)
