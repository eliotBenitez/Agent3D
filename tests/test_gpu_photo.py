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
                out_p = Path(photo["file"])
                self.assertTrue(out_p.is_file())
                with Image.open(out_p) as im:
                    self.assertEqual(im.size, (160, 120))
                    # Ensure frame is lit and has non-uniform pixels (shadows/shading)
                    extrema = im.getextrema()
                    self.assertGreater(max(hi for _lo, hi in extrema), 60)
                    self.assertGreater(max(hi - lo for lo, hi in extrema), 40)


if __name__ == "__main__":
    unittest.main()
