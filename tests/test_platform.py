"""Unit tests for cross-platform helpers and native_photo compile commands."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent3d.native_photo import _compile_command
from agent3d.platform_utils import (
    cache_dir,
    file_lock,
    popen_session_kwargs,
)


class PlatformUtilsTests(unittest.TestCase):
    def test_file_lock_creates_and_reacquires(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "sub" / ".lock"
            with file_lock(lock_path):
                self.assertTrue(lock_path.exists())
            with file_lock(lock_path):
                self.assertTrue(lock_path.is_file())

    def test_zero_bob_references_in_src(self):
        src_dir = Path(__file__).resolve().parents[1] / "src" / "agent3d"
        forbidden = ("resolve_bob", "bob_candidates", "bob_common", "bob_fx", "bob_views", "compile_bob", "render_bob")
        for py_file in sorted(src_dir.glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, text, f"Unexpected {token!r} left in {py_file.name}")

    def test_cache_dir_platforms(self):
        with patch.dict("os.environ", {"XDG_CACHE_HOME": "/tmp/xdg-cache"}, clear=False):
            self.assertEqual(cache_dir("agent3d", plat="linux"), Path("/tmp/xdg-cache") / "agent3d")

        env_no_xdg = {"LOCALAPPDATA": "/tmp/win-local"}
        with patch.dict("os.environ", env_no_xdg, clear=True):
            self.assertEqual(
                cache_dir("agent3d", plat="win32"),
                Path("/tmp/win-local") / "agent3d" / "cache",
            )
            with patch("pathlib.Path.home", return_value=Path("/tmp/fake-home")):
                self.assertEqual(
                    cache_dir("agent3d", plat="darwin"),
                    Path("/tmp/fake-home") / "Library" / "Caches" / "agent3d",
                )
                self.assertEqual(
                    cache_dir("agent3d", plat="linux"),
                    Path("/tmp/fake-home") / ".cache" / "agent3d",
                )

    def test_popen_session_kwargs(self):
        self.assertEqual(popen_session_kwargs("linux"), {"start_new_session": True})
        self.assertEqual(popen_session_kwargs("darwin"), {"start_new_session": True})
        win_kw = popen_session_kwargs("win32")
        self.assertIn("creationflags", win_kw)

    def test_native_photo_compile_command_platforms(self):
        src = Path("src/agent3d/native_photo.cpp")
        out = Path("photo")

        with patch.dict("os.environ", {}, clear=True):
            cmd, _ = _compile_command(
                src, out, plat="linux", which=lambda n: "/usr/bin/g++" if n == "g++" else None
            )
            self.assertEqual(cmd[0], "/usr/bin/g++")
            self.assertIn("-fopenmp", cmd)
            self.assertIn("-lembree4", cmd)

            cmd_mac, _ = _compile_command(
                src,
                out,
                plat="darwin",
                which=lambda n: "/usr/bin/clang++" if n == "clang++" else None,
            )
            self.assertEqual(cmd_mac[0], "/usr/bin/clang++")
            self.assertIn("-Xpreprocessor", cmd_mac)
            self.assertIn("-fopenmp", cmd_mac)
            self.assertIn("-lomp", cmd_mac)

            cmd_msvc, _ = _compile_command(
                src,
                Path("photo.exe"),
                plat="win32",
                which=lambda n: "C:/MSVC/cl.exe" if n == "cl" else None,
            )
            self.assertIn("/std:c++17", cmd_msvc)
            self.assertIn("/openmp", cmd_msvc)
            self.assertIn("embree4.lib", cmd_msvc)

            cmd_mingw, _ = _compile_command(
                src,
                Path("photo.exe"),
                plat="win32",
                which=lambda n: "C:/msys64/g++.exe" if n == "g++" else None,
            )
            self.assertEqual(cmd_mingw[0], "C:/msys64/g++.exe")
            self.assertIn("-fopenmp", cmd_mingw)
            self.assertIn("-lOpenImageDenoise", cmd_mingw)

        with patch.dict(
            "os.environ",
            {
                "CXX": "custom-cxx",
                "AGENT3D_CXXFLAGS": "-march=native -DNDEBUG",
                "AGENT3D_LDFLAGS": "-L/opt/custom/lib",
                "EMBREE_DIR": "/opt/embree",
                "OIDN_DIR": "/opt/oidn",
            },
            clear=True,
        ):
            cmd_env, _ = _compile_command(src, out, plat="linux", which=lambda _: None)
            self.assertEqual(cmd_env[0], "custom-cxx")
            self.assertIn("-march=native", cmd_env)
            self.assertIn("-DNDEBUG", cmd_env)
            self.assertIn(f"-I{Path('/opt/embree') / 'include'}", cmd_env)
            self.assertIn(f"-L{Path('/opt/oidn') / 'lib'}", cmd_env)
            self.assertIn("-L/opt/custom/lib", cmd_env)


if __name__ == "__main__":
    unittest.main()
