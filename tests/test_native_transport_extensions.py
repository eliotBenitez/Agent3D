"""Non-image checks for native transport, paging and physical-device routing."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from agent3d import native_photo as photo
from agent3d.glb_tools import read_glb, write_glb, write_scene_glb
from agent3d.mesh_stage import _MeshObj
from agent3d.sdk import Scene, run_code_snippet

HERE = Path(__file__).parent
SRC = HERE.parent / "src" / "agent3d"


class NativeTransportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "test.glb"
        obj = _MeshObj("plate", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)], {})
        write_scene_glb([obj], self.path)
        gltf, buf = read_glb(self.path)
        gltf["nodes"][0]["name"] = "p_plate"
        gltf["nodes"].append({"name": "other", "mesh": 0, "translation": [2, 0, 0]})
        gltf["scenes"][0]["nodes"].append(1)
        write_glb(gltf, buf, self.path)
        self.doc = {"scene": {"camera": {"at": [2, -3, 5], "look": [0, 0, 0], "fov": 45}}}

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++")
                         and Path("/usr/include/embree4/rtcore.h").exists()
                         and Path("/usr/include/OpenImageDenoise/oidn.hpp").exists(), "Native SDK required")
    def test_native_intersections_layers_media_and_page_faults(self):
        exe = self.root / "probe"
        cmd, _ = photo._compile_command(HERE / "native_transport_probe.cpp", exe)
        cmd[1:1] = ["-I", str(SRC)]
        cmd.remove("-O3")
        subprocess.run(cmd, check=True)
        options = {
            "bsdf_layers": {"plate": [
                {"coverage": 0.25, "ior": 1.4, "color": [1, 0, 0]},
                {"ior": 1.6, "color": [0, 0, 1]},
            ]},
            "medium_priority": {"plate": 2, "other": 8},
            "instance_groups": [["plate", "other"]],
        }
        cfg, _ = photo._build_v2_config(self.path, options, self.root)
        packed = self.root / "scene.bin"
        with packed.open("wb") as stream:
            photo._write_scene(stream, self.path, self.doc, None)
        for enabled in (False, True):
            env = photo._device_env({"out_of_core": enabled, "page_threshold_bytes": 1}, False, 8)
            env["AGENT3D_V2_CONFIG"] = str(cfg)
            with packed.open("rb") as stream:
                subprocess.run([exe], stdin=stream, env=env, check=True, timeout=30)

    @unittest.skipUnless(shutil.which("g++") and Path("/usr/include/vulkan/vulkan.h").exists(),
                         "Vulkan SDK required")
    def test_vulkan_migration(self):
        exe = self.root / "vk"
        subprocess.run(["g++", "-std=c++17", "-I", SRC, HERE / "vulkan_memory_probe.cpp",
                        "-lvulkan", "-o", exe], check=True)
        result = subprocess.run([exe], env=dict(os.environ, AGENT3D_VRAM_MB="1"), timeout=30)
        if result.returncode == 77:
            self.skipTest("No separate Vulkan heaps with mappable device-local storage")
        result.check_returncode()

    def test_mapped_glb(self):
        model, data = read_glb(self.path, mapped=True)
        self.assertIsInstance(data, memoryview)
        self.assertTrue(data.readonly)
        self.assertEqual((model, bytes(data)), read_glb(self.path))

    def test_reject_invalid_settings(self):
        for params in ({"gpu_devices": [1, 1]}, {"gpu_devices": [-1]}, {"gpu_devices": []},
                       {"gpu_devices": [0, 1, 2]}, {"vram_budget_mb": 0}, {"out_of_core": True}):
            with self.assertRaises(ValueError):
                photo._device_env(params, True, 2)
        for params in ({"instance_groups": [["plate"], ["plate"]]},
                       {"bsdf_layers": {"plate": [{"ior": float("nan")}]}},
                       {"bsdf_layers": {"plate": [{"coverage": 2}]}},
                       {"medium_priority": {"missing": 1}}, {"medium_priority": {"plate": 2.5}}):
            with self.assertRaises(ValueError):
                photo._build_v2_config(self.path, params, self.root)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux paging")
    def test_codemode_passes_options_to_native_process(self):
        project = self.root / "project"
        with Scene(project) as scene:
            scene.apply({"mode": "solid", "params": {}, "objects": {
                "panel": {"shape": ["box", 1, 1, 1], "at": [0, 0, 0.5]},
            }})
            self.assertIn("render_v2", scene.schema("scene.render_photo")["properties"])

        def check(args, path, timeout, env, render_control):
            self.assertTrue(path.stat().st_size)
            lines = Path(env["AGENT3D_V2_CONFIG"]).read_text()
            self.assertIn("medium_priority 0 7", lines)
            self.assertIn("bsdf_layer 0 ", lines)
            self.assertIn("instance_group 0", lines)
            self.assertEqual(env["AGENT3D_PAGE_BYTES"], "4096")
            raise RuntimeError("preflight complete")

        with (
            patch.object(photo, "_executable", return_value="probe"),
            patch.object(photo, "_run_native_subprocess", side_effect=check),
            self.assertRaisesRegex(RuntimeError, "preflight complete"),
        ):
            run_code_snippet(project, """scene.render_photo(backend="cpu", render_v2={
                "bsdf_layers": {"panel": [{"type": "coat"}]},
                "medium_priority": {"panel": 7}, "instance_groups": [["panel"]],
                "out_of_core": True, "page_threshold_bytes": 4096,
            })""")

    def test_tile_protocol_and_duplicate_uuid(self):
        # Protocol fixture only. Physical multi-GPU acceptance requires two devices.
        out = self.root / "tiles.png"
        devices = ["a", "b"]

        def worker(args, path, timeout, env, render_control):
            index = int(env["AGENT3D_GPU_INDEX"])
            self.assertTrue(path.is_file())
            cfg = Path(env["AGENT3D_V2_CONFIG"]).read_text().strip().split()
            self.assertEqual(cfg[0], "tile")
            _, top, width, end = map(int, cfg[1:])
            log = f"AGENT3D_GPU_UUID: {devices[index]}".encode()
            return 0, bytes([index + 1]) * (3 * width * (end - top)), log

        with (
            patch.object(photo, "_executable", return_value="probe"),
            patch.object(photo, "_run_native_subprocess", side_effect=worker),
        ):
            def run():
                return photo.render_native(self.path, self.doc, out, 8, 9, 4, None, 10, vulkan=True,
                                           render_v2={"gpu_devices": [0, 1]})
            self.assertEqual(run()["tiles_rendered"], 2)
            with Image.open(out) as image:
                self.assertEqual([image.getpixel((1, y))[0] for y in range(9)], [1] * 4 + [2] * 5)
            devices[1] = "a"
            with self.assertRaisesRegex(ValueError, "distinct physical"):
                run()

    def test_sdk_vulkan_budget_and_device_reach_worker(self):
        def check(args, path, timeout, env, render_control):
            self.assertEqual(env["AGENT3D_GPU_INDEX"], "3")
            self.assertEqual(env["AGENT3D_VRAM_MB"], "64")
            raise RuntimeError("gpu preflight complete")

        with (
            Scene(self.root / "gpu") as scene,
            patch.object(photo, "_executable", return_value="probe"),
            patch.object(photo, "_run_native_subprocess", side_effect=check),
        ):
            scene.apply({"mode": "solid", "params": {}, "objects": {
                "panel": {"shape": ["box", 1, 1, 1], "at": [0, 0, 0.5]},
            }})
            with self.assertRaisesRegex(RuntimeError, "gpu preflight complete"):
                scene.render_photo(backend="gpu", render_v2={"gpu_devices": [3], "vram_budget_mb": 64})

    @unittest.skipUnless(os.environ.get("AGENT3D_COLAB_MULTI_GPU") == "1", "Two physical Colab GPUs required")
    def test_physical_multi_gpu(self):
        with Scene(self.root / "gpu") as scene:
            scene.apply({"mode": "solid", "params": {}, "objects": {
                "panel": {"shape": ["box", 1, 1, 1], "at": [0, 0, 0.5]},
            }})
            result = scene.render_photo(size="320x240", spp=8, backend="gpu",
                                        render_v2={"gpu_devices": [0, 1]})
            tiles = result["gpu_tiles"]
            self.assertEqual(len({t["device_uuid"] for t in tiles}), 2)
            self.assertEqual([t["rect"] for t in tiles], [(0, 0, 320, 120), (0, 120, 320, 240)])
            with Image.open(result["file"]) as image:
                self.assertEqual(image.size, (320, 240))
                for tile in tiles:
                    lo, hi = image.crop(tile["rect"]).convert("L").getextrema()
                    self.assertGreater(hi, lo)
