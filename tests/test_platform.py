"""Unit tests for cross-platform helpers and native_photo compile commands."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent3d.native_photo import _compile_command
from agent3d.platform_utils import (
    bob_candidates,
    cache_dir,
    file_lock,
    popen_session_kwargs,
    resolve_bob,
)


class PlatformUtilsTests(unittest.TestCase):
    def test_file_lock_creates_and_reacquires(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "sub" / ".lock"
            with file_lock(lock_path):
                self.assertTrue(lock_path.exists())
            with file_lock(lock_path):
                self.assertTrue(lock_path.is_file())

    def test_resolve_bob_env_override(self):
        with patch.dict("os.environ", {"BOB": "/custom/bob"}):
            self.assertEqual(resolve_bob(), "/custom/bob")

    def test_resolve_bob_platform_candidates(self):
        self.assertEqual(bob_candidates("linux", "x86_64")[0], "bob-linux-x86_64")
        self.assertEqual(bob_candidates("linux", "aarch64")[0], "bob-linux-aarch64")
        self.assertEqual(bob_candidates("darwin", "arm64")[0], "bob-macos-arm64")
        self.assertEqual(bob_candidates("darwin", "x86_64")[0], "bob-macos-x86_64")
        self.assertEqual(bob_candidates("win32", "AMD64")[0], "bob-windows-x86_64.exe")
        self.assertEqual(bob_candidates("win32", "ARM64")[0], "bob-windows-arm64.exe")

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            dist = work / "bob" / "dist"
            dist.mkdir(parents=True)
            bundled = dist / "bob-macos-arm64"
            bundled.write_bytes(b"")
            with patch.dict("os.environ", {}, clear=False):
                import os

                os.environ.pop("BOB", None)
                got = resolve_bob(
                    work_dir=work,
                    plat="darwin",
                    arch="arm64",
                    which=lambda _: "/usr/local/bin/bob",
                )
            self.assertEqual(got, str(bundled))

    def test_cache_dir_platforms(self):
        with patch.dict("os.environ", {"XDG_CACHE_HOME": "/tmp/xdg-cache"}, clear=False):
            self.assertEqual(cache_dir("agent3d", plat="linux"), Path("/tmp/xdg-cache") / "agent3d")

        env_no_xdg = {"LOCALAPPDATA": "/tmp/win-local"}
        with patch.dict("os.environ", env_no_xdg, clear=True):
            self.assertEqual(
                cache_dir("agent3d", plat="win32"),
                Path("/tmp/win-local") / "agent3d" / "cache",
            )
            self.assertEqual(
                cache_dir("agent3d", plat="darwin"),
                Path.home() / "Library" / "Caches" / "agent3d",
            )
            self.assertEqual(
                cache_dir("agent3d", plat="linux"),
                Path.home() / ".cache" / "agent3d",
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
            self.assertIn("-I/opt/embree/include", cmd_env)
            self.assertIn("-L/opt/oidn/lib", cmd_env)
            self.assertIn("-L/opt/custom/lib", cmd_env)


if __name__ == "__main__":
    unittest.main()
