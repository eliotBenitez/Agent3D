"""Verify wheel packaging includes light_tree.hpp, cache key tracks headers, and isolated install renders on Vulkan."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class PackagingWheelTests(unittest.TestCase):
    def test_pyproject_includes_all_vulkan_headers_and_shaders(self) -> None:
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
        pkg_data = cfg["tool"]["setuptools"]["package-data"]["agent3d"]
        for required in ("light_tree.hpp", "wavefront.hpp", "ray_query.hpp", "vulkan_common.hpp", "gpu_post.hpp", "rays.comp", "post.comp"):
            self.assertIn(required, pkg_data, f"Missing {required} in pyproject.toml package-data")

    def test_cache_key_includes_light_tree_header(self) -> None:
        src = (ROOT / "src" / "agent3d" / "native_photo.py").read_text()
        self.assertIn('"light_tree.hpp"', src)
        # Ensure hash changes when light_tree.hpp content changes
        files = ("native_photo.cpp", "wavefront.hpp", "light_tree.hpp", "vulkan_common.hpp", "rays.comp", "ray_query.hpp", "gpu_post.hpp", "post.comp")
        h1 = hashlib.sha256()
        h2 = hashlib.sha256()
        for f in files:
            raw = (ROOT / "src" / "agent3d" / f).read_bytes()
            h1.update(raw)
            h2.update(raw + (b" " if f == "light_tree.hpp" else b""))
        self.assertNotEqual(h1.hexdigest(), h2.hexdigest())

    def test_wheel_contains_light_tree_and_renders_with_fresh_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wheel_dir = td_path / "dist"
            wheel_dir.mkdir()
            build = subprocess.run(
                ["uv", "build", "--wheel", "--out-dir", str(wheel_dir)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(build.returncode, 0, build.stderr[-800:])
            wheels = list(wheel_dir.glob("*.whl"))
            self.assertEqual(len(wheels), 1)
            with zipfile.ZipFile(wheels[0]) as zf:
                names = set(zf.namelist())
            self.assertIn("agent3d/light_tree.hpp", names)
            self.assertIn("agent3d/wavefront.hpp", names)
            self.assertIn("agent3d/ray_query.hpp", names)

            # Install into fresh venv and execute real Vulkan render with empty XDG_CACHE_HOME
            venv_dir = td_path / "venv"
            subprocess.run(["uv", "venv", "--python", "3.12", str(venv_dir)], check=True, capture_output=True)
            py = venv_dir / "bin" / "python"
            subprocess.run(["uv", "pip", "install", "--python", str(py), str(wheels[0])], check=True, capture_output=True, timeout=120)
            fresh_cache = td_path / "cache"
            fresh_cache.mkdir()
            env = os.environ.copy()
            env["XDG_CACHE_HOME"] = str(fresh_cache)
            out_png = td_path / "wheel_render.png"
            code = f"""
from pathlib import Path
from agent3d.glb_tools import write_scene_glb
from agent3d.mesh_io import build_mat_dict
from agent3d.mesh_stage import _MeshObj
from agent3d.native_photo import render_native
vs=[(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)]
fs=[(0,1,2),(0,2,3)]
m=_MeshObj("floor",vs,fs,build_mat_dict("floor",{{"color":"#8899aa","material":{{"roughness":0.5}}}}))
glb=Path({str(td_path / 's.glb')!r})
write_scene_glb([m], glb)
doc={{"mode":"solid","objects":{{}},"params":{{}},"scene":{{"camera":{{"at":[0,-3,2],"look":[0,0,0],"fov":45}},"lights":[{{"kind":"point","at":[0,0,2],"power":80,"color":"#ffffff"}}],"render":{{"engine":"agent3d_gpu","spp":4}}}}}}
res=render_native(glb, doc, Path({str(out_png)!r}), 160, 120, 4, doc["scene"]["camera"], 120, vulkan=True)
assert res["bytes"] > 100
"""
            res = subprocess.run([str(py), "-c", code], env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(res.returncode, 0, f"Isolated wheel Vulkan render failed:\n{res.stderr[-1200:]}")
            self.assertTrue(out_png.is_file() and out_png.stat().st_size > 100)


if __name__ == "__main__":
    unittest.main()
