"""Unit and optional hardware tests for the Vulkan Compute GPU path tracer."""

from ctypes.util import find_library
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from agent3d.gpu_photo import _compile_gpu_commands
from agent3d.sdk import Scene


def _gpu_toolchain_available():
    has_glsl = bool(shutil.which("glslc") or shutil.which("glslangValidator"))
    has_cxx = bool(shutil.which("g++") or shutil.which("clang++"))
    has_vk = Path("/usr/include/vulkan/vulkan.h").exists() and bool(find_library("vulkan"))
    return has_glsl and has_cxx and has_vk


class GpuPhotoCommandTests(unittest.TestCase):
    def test_compile_gpu_commands_platforms(self):
        cpp = Path("gpu_photo.cpp")
        comp = Path("gpu_photo.comp")
        spv = Path("gpu_photo.spv")
        out = Path("gpu_photo")

        with patch.dict("os.environ", {}, clear=True):
            spv_cmd, cpp_cmd, _ = _compile_gpu_commands(
                cpp,
                comp,
                spv,
                out,
                plat="linux",
                which=lambda n: f"/usr/bin/{n}" if n in ("glslc", "g++") else None,
            )
            self.assertEqual(spv_cmd[0], "/usr/bin/glslc")
            self.assertIn("-lvulkan", cpp_cmd)

            spv_alt, cpp_mac, _ = _compile_gpu_commands(
                cpp,
                comp,
                spv,
                out,
                plat="darwin",
                which=lambda n: f"/opt/bin/{n}" if n in ("glslangValidator", "clang++") else None,
            )
            self.assertEqual(spv_alt[0], "/opt/bin/glslangValidator")
            self.assertIn("-V", spv_alt)
            self.assertEqual(cpp_mac[0], "/opt/bin/clang++")

        with patch.dict("os.environ", {"VULKAN_SDK": "/sdk/vulkan"}, clear=True):
            _spv, cpp_msvc, _ = _compile_gpu_commands(
                cpp,
                comp,
                spv,
                Path("gpu_photo.exe"),
                plat="win32",
                which=lambda n: f"C:/bin/{n}" if n in ("glslc", "cl") else None,
            )
            self.assertIn("/std:c++17", cpp_msvc)
            self.assertIn("vulkan-1.lib", cpp_msvc)

            _spv2, cpp_mingw, _ = _compile_gpu_commands(
                cpp,
                comp,
                spv,
                Path("gpu_photo.exe"),
                plat="win32",
                which=lambda n: f"C:/msys/{n}" if n in ("glslc", "g++") else None,
            )
            self.assertIn("-lvulkan-1", cpp_mingw)


@unittest.skipUnless(_gpu_toolchain_available(), "Vulkan SDK / glslc / C++ toolchain unavailable")
class GpuPhotoRenderTests(unittest.TestCase):
    def test_gpu_glass_photons_and_volume_match_reference(self):
        import numpy as np
        from agent3d.glb_tools import write_scene_glb
        from agent3d.hybrid import render_blend_photo
        from agent3d.mesh_stage import _MeshObj

        def plane(name, height, radius, transmission):
            return _MeshObj(
                name,
                [(-radius, -radius, height), (radius, -radius, height),
                 (radius, radius, height), (-radius, radius, height)],
                [(0, 1, 2), (0, 2, 3)],
                {
                    "name": name,
                    "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.06},
                    "extensions": {
                        "KHR_materials_transmission": {"transmissionFactor": transmission},
                        "KHR_materials_ior": {"ior": 1.48},
                    },
                },
            )

        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "glass.glb"
            write_scene_glb([plane("floor", 0, 4, 0), plane("pane", 1, 1.5, 1)], model)
            scene = {
                "camera": {"at": [0, -4, 1.4], "look": [0, 0, 0], "fov": 30},
                "lights": [{"kind": "area", "at": [0, 0, 3], "look": [0, 0, 0],
                            "power": 90, "size": 0.5}],
                "world": {"strength": 0, "mist": {"center": [0, 0, 1], "size": [6, 6, 5],
                                                   "density": 0.02}},
                "render": {"caustic_photons": 65536, "caustic_radius": 0.18},
            }

            def render(engine):
                scene["render"]["engine"] = engine
                out = Path(td) / (engine + ".png")
                render_blend_photo(model, {"scene": scene}, out, size="160x120", spp=8)
                with Image.open(out) as img:
                    return np.asarray(img, dtype=float)

            cpu = render("agent3d")
            gpu = render("agent3d_gpu")
            self.assertLess(np.abs(cpu - gpu).mean(), 7)
            scene["lights"][0]["visible_transmission"] = False
            blocked = render("agent3d_gpu")
            self.assertGreater((gpu - blocked)[55:85, 60:100].mean(), 20)

    def test_wavefront_and_restir_gi_color_bleed_and_no_leak(self):
        import numpy as np
        from agent3d.glb_tools import write_scene_glb
        from agent3d.hybrid import render_blend_photo
        from agent3d.mesh_stage import _MeshObj

        def box_mesh(name, cx, cy, cz, sx, sy, sz, color):
            hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
            v = [
                (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
                (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
                (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
                (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
            ]
            f = [
                (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
            ]
            return _MeshObj(
                name, v, f,
                {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*color, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85}},
            )

        # Two-room box separated by an opaque wall at x = 0.
        # Left room (x < 0) is strongly lit with a red back wall (color bleed);
        # right room (x > 0) is completely sealed and unlit (must stay dark — no light leak!).
        meshes = [
            box_mesh("floor", 0, 0, -0.1, 8, 6, 0.2, [0.82, 0.82, 0.82]),
            box_mesh("ceiling", 0, 0, 3.1, 8, 6, 0.2, [0.82, 0.82, 0.82]),
            box_mesh("back_red", -2.0, 2.9, 1.5, 4.0, 0.2, 3.2, [0.85, 0.12, 0.08]),
            box_mesh("back_white", 2.0, 2.9, 1.5, 4.0, 0.2, 3.2, [0.82, 0.82, 0.82]),
            box_mesh("left_wall", -3.9, 0, 1.5, 0.2, 6, 3.2, [0.82, 0.82, 0.82]),
            box_mesh("right_wall", 3.9, 0, 1.5, 0.2, 6, 3.2, [0.82, 0.82, 0.82]),
            box_mesh("divider", 0.0, 0.0, 1.5, 0.25, 6.2, 3.2, [0.5, 0.5, 0.5]),
        ]
        scene = {
            "camera": {"at": [0.0, -5.2, 1.5], "look": [0.0, 1.0, 1.2], "fov": 52},
            "lights": [
                {"kind": "area", "at": [-2.0, -0.5, 2.8], "look": [-2.0, 1.5, 0.0], "power": 180, "size": 1.2, "color": "#fff8f0"},
            ],
            "world": {"color": "#000000", "strength": 0.0},
            "render": {"engine": "agent3d_gpu", "tonemap": "agx"},
        }
        with tempfile.TemporaryDirectory() as td:
            model, out = Path(td) / "rooms.glb", Path(td) / "rooms.png"
            write_scene_glb(meshes, model)
            env = {
                "AGENT3D_DENOISER": "svgf",
                "AGENT3D_WAVEFRONT": "on",
                "AGENT3D_RESTIR": "on",
                "AGENT3D_RESTIR_GI": "on",
                "AGENT3D_ADAPTIVE": "on",
            }
            with patch.dict("os.environ", env):
                meta = render_blend_photo(model, {"scene": scene}, out, size="160x120", spp=8)
            with Image.open(out) as img:
                gpu = np.asarray(img, dtype=float)
            scene["render"]["engine"] = "agent3d"
            render_blend_photo(model, {"scene": scene}, out, size="160x120", spp=16)
            with Image.open(out) as img:
                cpu = np.asarray(img, dtype=float)

            self.assertTrue(meta.get("wavefront"))
            self.assertTrue(meta.get("restir_gi"))
            prof = meta.get("gpu_profile", {})
            self.assertGreater(prof.get("total", 0.0), 0.0)
            self.assertTrue(all(np.isfinite(v) and v >= 0.0 for v in prof.values()))
            # Right room (x > 0 -> image columns 95..150, rows 30..95) must have NO light leak!
            right_room = gpu[30:95, 95:150]
            self.assertLess(right_room.mean(), 3.0, f"Light leak detected in sealed room: mean={right_room.mean():.2f}")
            # Left room floor (rows 80..110, cols 15..65) must exhibit red color bleeding (R > B).
            left_floor = gpu[80:110, 15:65]
            self.assertGreater(left_floor[:, :, 0].mean() - left_floor[:, :, 2].mean(), 7.0,
                               f"Missing red color bleed on left floor: RGB={left_floor.mean(axis=(0,1))}")
            # Overall error vs CPU stays bounded.
            self.assertLess(np.abs(gpu - cpu).mean(), 8.0)

    def test_wavefront_flag_combinations_no_oob(self):
        import numpy as np
        from agent3d.glb_tools import write_scene_glb
        from agent3d.hybrid import render_blend_photo
        from agent3d.mesh_stage import _MeshObj

        floor = _MeshObj(
            "floor", [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)],
            [(0, 1, 2), (0, 2, 3)],
            {"name": "floor", "pbrMetallicRoughness": {"baseColorFactor": [0.75, 0.72, 0.68, 1], "metallicFactor": 0, "roughnessFactor": 0.6}},
        )
        wall = _MeshObj(
            "wall", [(-4, 2.5, 0), (4, 2.5, 0), (4, 2.5, 3), (-4, 2.5, 3)],
            [(0, 1, 2), (0, 2, 3)],
            {"name": "wall", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.25, 0.2, 1], "metallicFactor": 0, "roughnessFactor": 0.7}},
        )
        scene = {
            "camera": {"at": [0, -4.5, 2.0], "look": [0, 0.5, 0.6], "fov": 45},
            "lights": [{"kind": "area", "at": [0, -0.5, 2.8], "look": [0, 0.5, 0], "power": 150, "size": 1.2}],
            "world": {"color": "#6f89b0", "strength": 0.2},
            "render": {"engine": "agent3d_gpu", "tonemap": "agx"},
        }
        with tempfile.TemporaryDirectory() as td:
            model, out = Path(td) / "combo.glb", Path(td) / "combo.png"
            write_scene_glb([floor, wall], model)
            # Combination 1: Wavefront + SVGF without ReSTIR DI or Adaptive (tests #2 and #3).
            env_no_di = {
                "AGENT3D_DENOISER": "svgf",
                "AGENT3D_WAVEFRONT": "on",
                "AGENT3D_RESTIR": "off",
                "AGENT3D_ADAPTIVE": "off",
                "AGENT3D_RESTIR_GI": "off",
            }
            # Combination 2: Wavefront + SVGF + ReSTIR GI without ReSTIR DI (tests #1).
            env_gi_only = {
                "AGENT3D_DENOISER": "svgf",
                "AGENT3D_WAVEFRONT": "on",
                "AGENT3D_RESTIR": "off",
                "AGENT3D_ADAPTIVE": "off",
                "AGENT3D_RESTIR_GI": "on",
            }
            for env in (env_no_di, env_gi_only):
                with patch.dict("os.environ", env):
                    meta = render_blend_photo(model, {"scene": scene}, out, size="160x120", spp=4)
                with Image.open(out) as img:
                    arr = np.asarray(img, dtype=float)
                self.assertTrue(meta.get("wavefront"))
                self.assertFalse(meta.get("restir"))
                self.assertTrue(np.isfinite(arr).all())
                self.assertGreater(arr.mean(), 20.0)
                prof = meta.get("gpu_profile", {})
                self.assertGreater(prof.get("wf_total", 0.0), 0.0)
            # Also verify 2-frame resident SVGF accumulation under Wavefront with DI/Adaptive off.
            doc = {
                "mode": "solid", "params": {}, "objects": {},
                "geo_nodes": {
                    "floor": {"color": "#bfb8ae", "metallic": 0.0, "output": "g", "nodes": {"g": {"type": "box", "size": [6, 6, 0.2]}}, "at": [0, 0, -0.1]},
                    "cube": {"color": "#cc4033", "metallic": 0.0, "output": "c", "nodes": {"c": {"type": "box", "size": [1, 1, 1]}}, "at": [0, 0, 0.5]},
                },
                "scene": scene,
            }
            with Scene(td) as s:
                s.apply(doc)
                with patch.dict("os.environ", env_no_di):
                    sess = s.session()
                    try:
                        f1 = sess.preview(backend="gpu", size=(160, 120), spp=4)
                        f2 = sess.preview(backend="gpu", size=(160, 120), spp=4)
                        self.assertEqual(f1["svgf_frame"], 1)
                        self.assertEqual(f2["svgf_frame"], 2)
                        with Image.open(f2["file"]) as img:
                            a2 = np.asarray(img, dtype=float)
                        self.assertTrue(np.isfinite(a2).all())
                        self.assertGreater(a2.mean(), 20.0)
                    finally:
                        sess.close()

    def test_postprocess_and_compute_fallback(self):
        import numpy as np
        from agent3d.glb_tools import write_scene_glb
        from agent3d.hybrid import render_blend_photo
        from agent3d.mesh_stage import _MeshObj

        panel = _MeshObj(
            "panel", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)],
            [(0, 1, 2), (0, 2, 3)], {"name": "light", "emissiveFactor": [1, 0.6, 0.1]},
        )
        scene = {
            "camera": {"at": [0, -2, 3], "look": [0, 0, 0], "fov": 55},
            "world": {"strength": 0.25},
            "lights": [{"kind": "point", "at": [0, 0, 1], "power": 250}],
            "render": {"engine": "agent3d_gpu", "tonemap": "agx", "bloom": 0.2},
        }
        with tempfile.TemporaryDirectory() as td:
            model, out = Path(td) / "panel.glb", Path(td) / "panel.png"
            write_scene_glb([panel], model)

            def render(rt, post, denoiser="vulkan"):
                env = {"AGENT3D_RT": rt, "AGENT3D_GPU_POST": post, "AGENT3D_DENOISER": denoiser}
                with patch.dict("os.environ", env):
                    meta = render_blend_photo(model, {"scene": scene}, out, size="173x127",
                                              spp=4, transparent=True)
                with Image.open(out) as img:
                    return meta, np.array(img, dtype=float)

            fallback, ref = render("off", "off")
            self.assertEqual(fallback["traversal"], "compute BVH")
            self.assertEqual(fallback["postprocess"], "CPU")
            oidn, control = render("off", "on", "oidn")
            self.assertTrue(oidn["postprocess"].startswith("Vulkan + OIDN"))
            self.assertLess(np.abs(control - ref).mean(), 3)
            unfiltered, raw = render("off", "on", "off")
            self.assertEqual(unfiltered["postprocess"], "Vulkan + unfiltered")
            svgf, filtered = render("off", "on", "svgf")
            self.assertEqual(svgf["svgf_frame"], 1)
            self.assertEqual(svgf["postprocess"], "Vulkan + SVGF")
            self.assertTrue(svgf["restir"])
            self.assertTrue(svgf["adaptive"])
            np.testing.assert_array_equal(filtered[:, :, 3], raw[:, :, 3])
            for mode in ("off", "auto"):
                meta, pixels = render(mode, "on")
                self.assertIn(meta["traversal"], ("compute BVH", "VK_KHR_ray_query"))
                self.assertEqual(meta["postprocess"], "Vulkan + A-Trous")
                self.assertFalse(meta["restir"])
                self.assertFalse(meta["adaptive"])
                if mode == "off":
                    np.testing.assert_array_equal(pixels[:, :, 3], raw[:, :, 3])
                self.assertLess(np.abs(pixels[:, :, :3] - ref[:, :, :3]).mean(), 3)
                self.assertLess(np.abs(pixels[:, :, 3] - ref[:, :, 3]).mean(), 1)

    def test_restir_di_and_adaptive_match_reference(self):
        import numpy as np
        from agent3d.glb_tools import write_scene_glb
        from agent3d.hybrid import render_blend_photo
        from agent3d.mesh_stage import _MeshObj

        floor = _MeshObj(
            "floor",
            [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)],
            [(0, 1, 2), (0, 2, 3)],
            {"name": "floor", "pbrMetallicRoughness": {"baseColorFactor": [0.75, 0.75, 0.75, 1], "metallicFactor": 0, "roughnessFactor": 0.6}},
        )
        blocker = _MeshObj(
            "blocker",
            [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0),
             (-0.5, -0.5, 1.0), (0.5, -0.5, 1.0), (0.5, 0.5, 1.0), (-0.5, 0.5, 1.0)],
            [(4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)],
            {"name": "blocker", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.25, 0.2, 1], "metallicFactor": 0, "roughnessFactor": 0.35}},
        )
        lamp = _MeshObj(
            "lamp",
            [(-0.8, 2.2, 2.2), (0.8, 2.2, 2.2), (0.8, 2.2, 2.8), (-0.8, 2.2, 2.8)],
            [(0, 1, 2), (0, 2, 3)],
            {"name": "lamp", "emissiveFactor": [1.0, 0.85, 0.55], "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 6.0}}},
        )
        scene = {
            "camera": {"at": [0.0, -4.5, 2.4], "look": [0.0, 0.0, 0.4], "fov": 40},
            "lights": [
                {"kind": "area", "at": [-2.2, -1.5, 3.0], "look": [0, 0, 0], "power": 180, "size": 1.2, "color": "#fff2df"},
                {"kind": "point", "at": [2.2, -1.0, 2.2], "power": 120, "size": 0.25, "color": "#cfe4ff"},
                {"kind": "point", "at": [0.0, 2.0, 1.8], "power": 90, "size": 0.2, "color": "#ffd8a8"},
                {"kind": "spot", "at": [-1.2, 2.0, 3.2], "look": [0, 0, 0], "power": 150, "angle": 35, "color": "#ffffff"},
                {"kind": "sun", "dir": [0.4, 0.3, -0.8], "power": 0.8, "color": "#fffaf0"},
            ],
            "world": {"color": "#6f89b0", "strength": 0.25},
            "render": {"engine": "agent3d_gpu", "tonemap": "agx"},
        }
        with tempfile.TemporaryDirectory() as td:
            model, out = Path(td) / "multi.glb", Path(td) / "multi.png"
            write_scene_glb([floor, blocker, lamp], model)

            def render(engine, env):
                scene["render"]["engine"] = engine
                with patch.dict("os.environ", env):
                    meta = render_blend_photo(model, {"scene": scene}, out, size="173x127", spp=16)
                with Image.open(out) as img:
                    return meta, np.asarray(img, dtype=float)

            _, cpu_ref = render("agent3d", {})
            m_off, img_off = render("agent3d_gpu", {"AGENT3D_DENOISER": "svgf", "AGENT3D_RESTIR": "off", "AGENT3D_ADAPTIVE": "off"})
            m_on, img_on = render("agent3d_gpu", {"AGENT3D_DENOISER": "svgf", "AGENT3D_RESTIR": "on", "AGENT3D_ADAPTIVE": "on"})
            self.assertFalse(m_off["restir"])
            self.assertFalse(m_off["adaptive"])
            self.assertTrue(m_on["restir"])
            self.assertTrue(m_on["adaptive"])
            self.assertTrue(np.isfinite(img_on).all())
            mae_off = float(np.abs(img_off - cpu_ref).mean())
            mae_on = float(np.abs(img_on - cpu_ref).mean())
            self.assertLess(mae_on, 6.0, f"ReSTIR+Adaptive single-shot MAE too high vs CPU: {mae_on:.3f} (off={mae_off:.3f})")
            self.assertLess(abs(float(img_on.mean() - cpu_ref.mean())), 4.0)
        # Also verify multi-frame convergence in a resident session.
        multi_doc = {
            "mode": "solid", "params": {}, "objects": {},
            "geo_nodes": {
                "floor": {"color": "#bfbfbf", "metallic": 0.0, "output": "g", "nodes": {"g": {"type": "box", "size": [8, 8, 0.2]}}, "at": [0, 0, -0.1]},
                "blocker": {"color": "#cc4033", "metallic": 0.0, "output": "b", "nodes": {"b": {"type": "box", "size": [1, 1, 1]}}, "at": [0, 0, 0.5]},
            },
            "scene": {**scene, "render": {"engine": "agent3d_gpu", "tonemap": "agx"}},
        }
        with tempfile.TemporaryDirectory() as td:
            with Scene(td) as s:
                s.apply(multi_doc)
                def run_8(env):
                    with patch.dict("os.environ", env):
                        sess = s.session()
                        try:
                            for _ in range(8):
                                fr = sess.preview(backend="gpu", size=(173, 127), spp=16)
                            with Image.open(fr["file"]) as img:
                                return np.asarray(img, dtype=float)
                        finally:
                            sess.close()
                ref8 = run_8({"AGENT3D_DENOISER": "svgf", "AGENT3D_RESTIR": "off", "AGENT3D_ADAPTIVE": "off"})
                on8 = run_8({"AGENT3D_DENOISER": "svgf", "AGENT3D_RESTIR": "on", "AGENT3D_ADAPTIVE": "on"})
                mae8 = float(np.abs(on8 - ref8).mean())
                self.assertLess(mae8, 2.5, f"ReSTIR+Adaptive 8-frame MAE too high vs SVGF: {mae8:.3f}")

    def test_gpu_render_scene_and_shadows(self):
        doc = {
            "mode": "solid",
            "params": {},
            "objects": {},
            "geo_nodes": {
                "floor": {
                    "color": "#d0d0d0",
                    "metallic": 0.0,
                    "output": "g",
                    "nodes": {
                        "g": {"type": "box", "size": [6.0, 6.0, 0.2]},
                    },
                    "at": [0.0, 0.0, -0.1],
                },
                "orb": {
                    "color": "#d4af37",
                    "metallic": 0.9,
                    "output": "s",
                    "nodes": {
                        "s": {"type": "uv_sphere", "radius": 0.5, "segments": 24, "rings": 12},
                    },
                    "at": [0.0, 0.0, 0.5],
                },
                "blocker": {
                    "color": "#cc4444",
                    "metallic": 0.0,
                    "output": "b",
                    "nodes": {
                        "b": {"type": "box", "size": [0.6, 0.6, 1.0]},
                    },
                    "at": [-1.2, 0.0, 0.5],
                },
            },
            "scene": {
                "camera": {"at": [0.0, -4.0, 2.2], "look": [0.0, 0.0, 0.4], "fov": 45},
                "render": {"engine": "agent3d_gpu", "tonemap": "agx", "exposure": 0.0},
                "lights": [{"kind": "point", "at": [2.2, -1.5, 3.0], "power": 250.0, "color": "#fff5e4"}],
                "world": {"color": "#88aadd", "strength": 0.25},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            with Scene(td) as s:
                s.apply(doc)
                photo = s.render_photo(size="160x120", spp=16)
                self.assertEqual(photo["engine"], "agent3d_gpu")
                self.assertTrue(photo.get("device"))
                self.assertEqual(photo["transport"], "Vulkan path tracing + GPU shading")
                out_p = Path(photo["file"])
                self.assertTrue(out_p.is_file())
                with Image.open(out_p) as im:
                    self.assertEqual(im.size, (160, 120))
                    # Ensure frame is lit and has non-uniform pixels (shadows/shading)
                    self.assertEqual(im.mode, "RGB")
                    extrema = im.getextrema()
                    self.assertGreater(max(hi for _lo, hi in extrema), 60)
                    self.assertGreater(max(hi - lo for lo, hi in extrema), 40)
                transparent = s.render_photo(size="160x120", spp=4, transparent=True)
                with Image.open(transparent["file"]) as im:
                    self.assertEqual(im.getchannel("A").getextrema(), (0, 255))


if __name__ == "__main__":
    unittest.main()
