"""Cross-platform helpers for file locking, cache dirs, and subprocesses."""

from contextlib import contextmanager
import os
from pathlib import Path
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
