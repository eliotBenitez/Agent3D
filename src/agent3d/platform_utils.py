"""Cross-platform helpers for file locking, Bob lookup, cache dirs, and subprocesses."""

from contextlib import contextmanager
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys


@contextmanager
def file_lock(path):
    """Acquire an exclusive advisory lock on `path` across POSIX and Windows."""
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as fh:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield fh
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield fh
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def bob_candidates(plat=None, arch=None):
    """Return ordered Bob executable filenames for the given OS and architecture."""
    p = (plat if plat is not None else sys.platform).lower()
    a = (arch if arch is not None else platform.machine()).lower()
    is_arm = a in ("arm64", "aarch64")
    if p.startswith("win"):
        if is_arm:
            return ["bob-windows-arm64.exe", "bob-windows-x86_64.exe", "bob.exe"]
        return ["bob-windows-x86_64.exe", "bob-win-x86_64.exe", "bob.exe"]
    if p == "darwin":
        if is_arm:
            return ["bob-macos-arm64", "bob-darwin-arm64", "bob"]
        return ["bob-macos-x86_64", "bob-darwin-x86_64", "bob"]
    if is_arm:
        return ["bob-linux-aarch64", "bob-linux-arm64", "bob"]
    return ["bob-linux-x86_64", "bob"]


def resolve_bob(work_dir=None, plat=None, arch=None, which=shutil.which):
    """Locate the Bob CLI binary via $BOB, bundled .runtime/bob/dist, or PATH."""
    env_bob = os.getenv("BOB")
    if env_bob:
        return env_bob
    base = Path(work_dir) if work_dir is not None else Path(__file__).resolve().parents[2] / ".runtime"
    dist = base / "bob" / "dist"
    candidates = bob_candidates(plat=plat, arch=arch)
    for name in candidates:
        candidate = dist / name
        if candidate.is_file():
            return str(candidate)
    found = which("bob")
    if found:
        return found
    return str(dist / candidates[0])


def cache_dir(app_name="agent3d", plat=None):
    """Return the per-user cache directory for the given platform."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / app_name
    p = (plat if plat is not None else sys.platform).lower()
    if p.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / app_name / "cache"
    if p == "darwin":
        return Path.home() / "Library" / "Caches" / app_name
    return Path.home() / ".cache" / app_name


def popen_session_kwargs(plat=None):
    """Return subprocess.Popen kwargs to isolate a child into its own process group."""
    p = (plat if plat is not None else sys.platform).lower()
    if p.startswith("win"):
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def terminate_process_tree(proc):
    """Terminate a child process and its descendants across POSIX and Windows."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
        except OSError:
            pass
        if proc.poll() is None:
            proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
