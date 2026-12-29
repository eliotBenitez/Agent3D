"""Small analytic scenes exercise the complete GLB → native photo path."""

import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from ctypes.util import find_library
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from PIL import Image

from agent3d.assembly import execute_scene
from agent3d.glb_tools import read_glb, write_glb, write_scene_glb
from agent3d.hybrid import render_blend_photo
from agent3d.mesh_stage import _MeshObj
from agent3d.native_photo import _write_scene


def card(cutoff):
    # Image coordinates run down from the top left. The two rows deliberately
    # differ so an OBJ-style V flip or ignoring the factor fails this check.
    texture = Image.new("RGBA", (16, 16), (0, 255, 0, 255))
    texture.paste((0, 255, 0, 128), (0, 0, 16, 8))
    raw = io.BytesIO()
    texture.save(raw, "PNG")
    material = {
        "name": "m_card",
        "alphaMode": "MASK",
        "alphaCutoff": cutoff,
        "emissiveFactor": [0, 1, 0],
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0},
            "baseColorFactor": [1, 1, 1, 0.6],
            "metallicFactor": 0,
        },
    }
    return _MeshObj(
        "p_card",
        [(-1, 0, 1), (-1, 0, -1), (1, 0, -1), (1, 0, 1)],
        [(0, 1, 2), (0, 2, 3)],
        material,
        uvs=[(0, 0), (0, 1), (1, 1), (1, 0)],
        pbr_bundle={
            "images": [{"mimeType": "image/png", "bytes": raw.getvalue()}],
            "textures": [{"source": 0}],
        },
    )


@unittest.skipUnless(
    shutil.which("g++") and find_library("embree4") and find_library("OpenImageDenoise"),
    "Optional CPU photo libraries unavailable",
)
class NativePhotoTests(unittest.TestCase):
    @patch.dict("os.environ", BOB="/missing/bob")
    def test_mask_threshold_uv_and_alpha_factor(self):
        doc = {
            "scene": {
                "camera": {"at": [0, -3, 0], "look": [0, 0, 0], "fov": 40},
                "render": {"engine": "agent3d"},
                "world": {"color": "#ff0000"},
            }
        }
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "card.glb"
            photo = Path(td) / "photo.png"
            for cutoff in (0.39, 0.25):
                write_scene_glb([card(cutoff)], model)
                info = render_blend_photo(model, doc, photo, size="160x120", spp=4)
                self.assertEqual(info["engine"], "agent3d")
                with Image.open(photo) as result:
                    self.assertEqual(result.size, (160, 120))
                    top = result.getpixel((80, 30))
                    bottom = result.getpixel((80, 90))
                    self.assertGreater(bottom[1], 180)
                    if cutoff == 0.39:
                        self.assertGreater(top[0], 180)
                        self.assertLess(top[1], 20)
                    else:
                        self.assertGreater(top[1], 180)

    def test_mask_is_respected_by_shadow_rays(self):
        # The camera looks straight at a diffuse wall. A point light is off
        # to its right, with the card halfway along the light path.
        wall = _MeshObj(
            "p_wall",
            [(-4, 1, 3), (-4, 1, -3), (4, 1, -3), (4, 1, 3)],
            [(0, 1, 2), (0, 2, 3)],
            {"name": "m_wall", "pbrMetallicRoughness": {"metallicFactor": 0}},
        )
        blocker = card(0.39)
        blocker.translation = (1.5, 0, 0)
        blocker.mat.pop("emissiveFactor")
        doc = {
            "scene": {
                "camera": {"at": [0, -3, 0], "look": [0, 1, 0], "fov": 40},
                "render": {"engine": "agent3d"},
                "lights": [{"kind": "point", "at": [3, -1, 0], "power": 800, "size": 0.05}],
                "world": {"strength": 0},
            }
        }
        with tempfile.TemporaryDirectory() as td:
            model, photo = Path(td) / "shadow.glb", Path(td) / "shadow.png"
            write_scene_glb([wall, blocker], model)
            engines = ["agent3d"]
            if find_library("vulkan") and (shutil.which("glslc") or shutil.which("glslangValidator")):
                engines.append("agent3d_gpu")
            for engine in engines:
                with self.subTest(engine=engine):
                    doc["scene"]["render"]["engine"] = engine
                    render_blend_photo(model, doc, photo, size="160x120", spp=8)
                    with Image.open(photo) as result:
                        self.assertGreater(result.getpixel((80, 30))[0], 150)
                        self.assertLess(result.getpixel((80, 90))[0], 30)

    def test_mask_is_respected_in_reflections(self):
        mirror = _MeshObj(
            "p_mirror",
            [(-4, 1, 3), (-4, 1, -3), (4, 1, -3), (4, 1, 3)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_mirror",
                "pbrMetallicRoughness": {"metallicFactor": 1, "roughnessFactor": 0},
            },
        )
        behind_camera = card(0.39)
        behind_camera.translation = (0, -4, 0)
        doc = {
            "scene": {
                "camera": {"at": [0, -3, 0], "look": [0, 1, 0], "fov": 16},
                "render": {"engine": "agent3d"},
                "world": {"color": "#ff0000"},
            }
        }
        with tempfile.TemporaryDirectory() as td:
            model, photo = Path(td) / "mirror.glb", Path(td) / "mirror.png"
            write_scene_glb([mirror, behind_camera], model)
            render_blend_photo(model, doc, photo, size="160x120", spp=16)
            with Image.open(photo) as result:
                self.assertLess(result.getpixel((80, 35))[1], 40)
                self.assertGreater(result.getpixel((80, 85))[1], 180)

    def test_environment_mist_boundary_water_bloom_glass_area_normal_dof(self):
        # 2x2 flat tangent-space normal map tilted slightly up-right.
        norm_img = Image.new("RGB", (4, 4), (160, 128, 250))
        norm_raw = io.BytesIO()
        norm_img.save(norm_raw, "PNG")
        floor = _MeshObj(
            "p_water",
            [(-4, -2, -1), (4, -2, -1), (4, 6, -1), (-4, 6, -1)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_water",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.1, 0.25, 0.4, 1],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.1,
                },
                "normalTexture": {"index": 0, "scale": 1.0},
            },
            uvs=[(0, 0), (1, 0), (1, 1), (0, 1)],
            pbr_bundle={
                "images": [{"mimeType": "image/png", "bytes": norm_raw.getvalue()}],
                "textures": [{"source": 0}],
            },
        )
        pane = _MeshObj(
            "p_glass",
            [(-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_glass",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.98, 1.0, 1],
                    "metallicFactor": 0,
                    "roughnessFactor": 0.04,
                },
                "extensions": {
                    "KHR_materials_transmission": {"transmissionFactor": 1.0},
                    "KHR_materials_ior": {"ior": 1.48},
                },
            },
        )
        emissive_box = _MeshObj(
            "p_lamp",
            [(-0.5, 3, -0.5), (0.5, 3, -0.5), (0.5, 3, 0.5), (-0.5, 3, 0.5)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_lamp",
                "emissiveFactor": [1, 0.9, 0.7],
                "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 6}},
            },
        )
        doc = {
            "scene": {
                "camera": {
                    "at": [0, -2, 0],
                    "look": [0, 2, 0],
                    "fov": 45,
                    "aperture": 0.02,
                    "focus": 3.0,
                },
                "world": {
                    "environment": "misty_pines",
                    "strength": 0.8,
                    "mist": {
                        "center": [0, 0, 0],
                        "size": [4, 4, 4],
                        "color": "#4499ff",
                        "density": 0.15,
                    },
                },
                "lights": [
                    {
                        "kind": "area",
                        "at": [2, -1, 3],
                        "look": [0, 1, -1],
                        "size": 1.5,
                        "power": 300,
                        "color": "#fff5e0",
                    }
                ],
                "render": {
                    "engine": "agent3d",
                    "water_material": "m_water",
                    "bloom": 0.1,
                    "exposure": 0.0,
                },
            }
        }
        with tempfile.TemporaryDirectory() as td:
            model, photo = Path(td) / "scene.glb", Path(td) / "scene.png"
            write_scene_glb([floor, pane, emissive_box], model)
            info = render_blend_photo(model, doc, photo, size="160x120", spp=8)
            self.assertEqual(info["engine"], "agent3d")
            with Image.open(photo) as result:
                self.assertEqual(result.size, (160, 120))
                center = result.getpixel((80, 60))
                self.assertGreater(sum(center), 200)
                # Mist blue tint + environment should produce a smooth non-black image.
                corner = result.getpixel((10, 10))
                self.assertGreater(corner[2], 30)

    def test_execute_scene_and_studio_http_dispatch_agent3d(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "agent3d_demo"
            proj.mkdir()
            doc = {
                "mode": "solid",
                "params": {},
                "objects": {"block": {"shape": ["box", 0.5, 0.5, 0.5], "color": "#44aa88"}},
                "scene": {
                    "camera": {"at": [1.5, -2.0, 1.2], "look": [0, 0, 0.25], "fov": 40},
                    "world": {"color": "#334455", "strength": 1.0},
                    "render": {"engine": "agent3d"},
                },
            }
            execute_scene(proj, "apply", doc, expected=0)
            res = execute_scene(proj, "render_photo", {"size": "160x120", "spp": 4, "transparent": True}, expected=1)
            self.assertEqual(res["engine"], "agent3d")
            with Image.open(res["file"]) as img:
                self.assertEqual(img.size, (160, 120))
                self.assertEqual(img.getchannel("A").getextrema(), (0, 255))

            server = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "agent3d.studio",
                    "--no-browser",
                    "--port",
                    "0",
                    "--workspace",
                    td,
                    str(proj),
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                url = server.stdout.readline().strip()
                payload = json.dumps(
                    {
                        "action": "render_photo",
                        "expected": 1,
                        "data": {"size": "160x120", "spp": 4, "transparent": True},
                    }
                ).encode()
                req = Request(
                    f"{url}api/{proj.name}/edit",
                    data=payload,
                    headers={"Content-Type": "application/json", "X-Agent3D": "studio"},
                    method="POST",
                )
                with urlopen(req, timeout=60) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read())
                self.assertEqual(body["size"], "160x120")
                self.assertGreater(body["bytes"], 100)
                with urlopen(url.rstrip("/") + body["url"], timeout=10) as response:
                    with Image.open(io.BytesIO(response.read())) as img:
                        self.assertEqual(img.getchannel("A").getextrema(), (0, 255))
            finally:
                server.terminate()
                server.wait(timeout=10)
                server.stdout.close()

    def test_agx_tonemap_and_look(self):
        gray = _MeshObj(
            "p_gray",
            [(-4, 2, -4), (4, 2, -4), (4, 2, 4), (-4, 2, 4)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_gray",
                "emissiveFactor": [0.18, 0.18, 0.18],
                "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0},
            },
        )
        bright = _MeshObj(
            "p_bright",
            [(-4, 2, -4), (4, 2, -4), (4, 2, 4), (-4, 2, 4)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_bright",
                "emissiveFactor": [2.0, 2.0, 2.0],
                "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0},
            },
        )
        warm = _MeshObj(
            "p_warm",
            [(-4, 2, -4), (4, 2, -4), (4, 2, 4), (-4, 2, 4)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_warm",
                "emissiveFactor": [1.0, 0.2, 0.0],
                "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0},
            },
        )
        cam = {"at": [0, -3, 0], "look": [0, 2, 0], "fov": 20}
        with tempfile.TemporaryDirectory() as td:
            def run(obj, render):
                model, out = Path(td) / "t.glb", Path(td) / "t.png"
                write_scene_glb([obj], model)
                doc = {"scene": {"camera": cam, "world": {"strength": 0}, "render": render}}
                render_blend_photo(model, doc, out, size="160x120", spp=4)
                with Image.open(out) as im:
                    return im.getpixel((80, 60))

            agx_gray = run(gray, {"engine": "agent3d", "tonemap": "agx", "look": "AgX - Medium High Contrast"})
            agx_bright = run(bright, {"engine": "agent3d", "tonemap": "agx", "look": "AgX - Medium High Contrast"})
            agx_warm = run(warm, {"engine": "agent3d", "tonemap": "agx", "look": "AgX - Medium High Contrast"})
            aces_warm = run(warm, {"engine": "agent3d", "tonemap": "aces"})
            self.assertAlmostEqual(agx_gray[0], 117, delta=5)
            self.assertGreater(agx_bright[0], agx_gray[0] + 60)
            # AgX insets saturated primaries, raising blue/green relative to ACES.
            self.assertGreater(agx_warm[2], aces_warm[2] + 20)

    def test_light_visible_glossy_flag(self):
        floor = _MeshObj(
            "p_floor",
            [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_floor",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.25, 0.25, 0.25, 1],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.08,
                },
            },
        )
        cam = {"at": [0, -3, 1.5], "look": [0, 0, 0], "fov": 30}
        with tempfile.TemporaryDirectory() as td:
            model, out = Path(td) / "gloss.glb", Path(td) / "gloss.png"
            write_scene_glb([floor], model)
            vals = {}
            for flag in (True, False):
                doc = {
                    "scene": {
                        "camera": cam,
                        "world": {"strength": 0},
                        "lights": [
                            {
                                "kind": "point",
                                "at": [0, 3, 1.5],
                                "power": 1200,
                                "size": 0.15,
                                "visible_glossy": flag,
                            }
                        ],
                        "render": {"engine": "agent3d", "tonemap": "agx"},
                    }
                }
                render_blend_photo(model, doc, out, size="160x120", spp=16)
                with Image.open(out) as im:
                    vals[flag] = im.getpixel((80, 60))[0]
            self.assertGreater(vals[False], 20)
            self.assertGreater(vals[True], vals[False] + 80)

    def test_hdr_environment_and_volume_bounces_zero(self):
        from PIL import ImageStat

        baffle = _MeshObj(
            "p_baffle",
            [(1, -0.7, -4), (1, 0.7, -4), (1, 0.7, 4), (1, -0.7, 4)],
            [(0, 1, 2), (0, 2, 3)],
            {
                "name": "m_baffle",
                "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 1},
            },
        )
        cam = {"at": [0, -3, 0], "look": [0, 0, 0], "fov": 16}
        with tempfile.TemporaryDirectory() as td:
            model, out = Path(td) / "vb.glb", Path(td) / "vb.png"
            write_scene_glb([baffle], model)
            doc_baffle = {
                "scene": {
                    "camera": cam,
                    "world": {
                        "strength": 0,
                        "mist": {"center": [0, 0, 0], "size": [8, 2, 6], "density": 0.2},
                    },
                    "lights": [{"kind": "point", "at": [2, 0, 0], "power": 8000, "size": 0.05}],
                    "render": {"engine": "agent3d", "volume_bounces": 0},
                }
            }
            render_blend_photo(model, doc_baffle, out, size="160x120", spp=64)
            with Image.open(out) as im:
                blocked = ImageStat.Stat(im.crop((60, 40, 100, 80))).mean[0]
            self.assertLess(blocked, 1.0)

            empty = _MeshObj(
                "p_floor",
                [(-1, -1, -20), (1, -1, -20), (1, 1, -20), (-1, 1, -20)],
                [(0, 1, 2), (0, 2, 3)],
                {"name": "m_floor", "pbrMetallicRoughness": {"metallicFactor": 0}},
            )
            write_scene_glb([empty], model)
            doc_env = {
                "scene": {
                    "camera": {"at": [0, 0, 0], "look": [0, 10, 0.5], "fov": 45},
                    "world": {
                        "environment": "misty_pines",
                        "strength": 1.0,
                        "mist": {"center": [0, 6, 0], "size": [10, 4, 6], "density": 0.1},
                    },
                    "render": {"engine": "agent3d", "tonemap": "agx", "volume_bounces": 0},
                }
            }
            render_blend_photo(model, doc_env, out, size="160x120", spp=16)
            with Image.open(out) as im:
                mean_rgb = ImageStat.Stat(im).mean
            self.assertGreater(sum(mean_rgb) / 3, 40)


class NativePhotoValidationTests(unittest.TestCase):
    def _simple_glb(self, path):
        write_scene_glb([card(0.39)], path)

    def test_rejects_invalid_camera_lights_environment_and_glb(self):
        base_cam = {"at": [0, -3, 0], "look": [0, 0, 0], "fov": 40}
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "ok.glb"
            self._simple_glb(glb)
            bad_docs = [
                {"scene": {"camera": {**base_cam, "look": [0, -3, 0]}, "render": {"engine": "agent3d"}}},
                {
                    "scene": {
                        "camera": base_cam,
                        "lights": [{"kind": "point", "power": 50}],
                        "render": {"engine": "agent3d"},
                    }
                },
                {
                    "scene": {
                        "camera": base_cam,
                        "world": {"environment": "unknown_sky"},
                        "render": {"engine": "agent3d"},
                    }
                },
            ]
            for doc in bad_docs:
                with self.subTest(doc=doc), self.assertRaises(ValueError):
                    _write_scene(io.BytesIO(), glb, doc, None)

            ok_doc = {"scene": {"camera": base_cam, "render": {"engine": "agent3d"}}}
            gltf, blob = read_glb(glb)

            no_idx = json.loads(json.dumps(gltf))
            del no_idx["meshes"][0]["primitives"][0]["indices"]
            p = Path(td) / "no_indices.glb"
            write_glb(no_idx, blob, p)
            with self.assertRaises(ValueError):
                _write_scene(io.BytesIO(), p, ok_doc, None)

            ext_img = json.loads(json.dumps(gltf))
            del ext_img["images"][0]["bufferView"]
            ext_img["images"][0]["uri"] = "external.png"
            p = Path(td) / "ext_img.glb"
            write_glb(ext_img, blob, p)
            with self.assertRaises(ValueError):
                _write_scene(io.BytesIO(), p, ok_doc, None)

            bad_tex = json.loads(json.dumps(gltf))
            bad_tex["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {}
            p = Path(td) / "bad_tex.glb"
            write_glb(bad_tex, blob, p)
            with self.assertRaises(ValueError):
                _write_scene(io.BytesIO(), p, ok_doc, None)

    @unittest.skipUnless(
        shutil.which("g++") and find_library("embree4") and find_library("OpenImageDenoise"),
        "Optional CPU photo libraries unavailable",
    )
    def test_supports_sun_spot_ortho_and_transparent(self):
        import numpy as np
        from agent3d.native_photo import render_native

        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "card.glb"
            self._simple_glb(glb)
            for light in (
                {"kind": "sun", "at": [0, -2, 3], "look": [0, 0, 0], "power": 2.5},
                {"kind": "spot", "at": [0, -2, 1], "look": [0, 0, 0], "power": 40.0, "size": 0.7},
            ):
                doc = {
                    "scene": {
                        "world": {"color": "#000000", "strength": 0.0},
                        "camera": {"at": [0, -2.2, 0], "look": [0, 0, 0], "fov": 40},
                        "lights": [light],
                        "render": {"engine": "agent3d"},
                    }
                }
                out = Path(td) / f"{light['kind']}.png"
                render_native(glb, doc, out, 128, 96, 4, None, 60)
                arr = np.asarray(Image.open(out).convert("RGB"))
                self.assertGreater(float(arr[48, 64].mean()), 20.0, f"{light['kind']} light did not illuminate card")

            ortho_doc = {
                "scene": {
                    "world": {"color": "#20242a", "strength": 0.5},
                    "camera": {"at": [0, -2.2, 0], "look": [0, 0, 0], "fov": 45, "ortho": True},
                    "lights": [{"kind": "area", "at": [0, -2, 1], "look": [0, 0, 0], "power": 60, "size": 1.0}],
                    "render": {"engine": "agent3d"},
                }
            }
            rgba_out = Path(td) / "ortho_rgba.png"
            render_native(glb, ortho_doc, rgba_out, 128, 96, 4, None, 60, transparent=True)
            rgba = np.asarray(Image.open(rgba_out))
            self.assertEqual(rgba.shape, (96, 128, 4))
            self.assertEqual(int(rgba[0, 0, 3]), 0)
            self.assertEqual(int(rgba[48, 64, 3]), 255)
