"""Real native OpenVDB (.vdb) I/O wrapper using libopenvdb via ctypes (14.24)."""

from __future__ import annotations

import ctypes
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np

from agent3d.platform_utils import cache_dir

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_BRIDGE_CPP = Path(__file__).with_name("openvdb_bridge.cpp")


def _compile_bridge() -> Path:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("No C++ compiler found to build OpenVDB bridge")
    src = _BRIDGE_CPP.read_bytes()
    digest = hashlib.sha256(src).hexdigest()[:16]
    out_dir = cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"libagent3d_openvdb_{digest}.so"
    if so_path.is_file():
        return so_path
    tmp_so = out_dir / f".tmp_{so_path.name}"
    cmd = [
        cxx,
        "-std=c++17",
        "-O3",
        "-shared",
        "-fPIC",
        str(_BRIDGE_CPP),
        "-o",
        str(tmp_so),
        "-lopenvdb",
        "-ltbb",
        "-lImath",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        cmd_no_tbb = [c for c in cmd if c != "-ltbb"]
        proc2 = subprocess.run(cmd_no_tbb, capture_output=True, text=True, check=False)
        if proc2.returncode != 0:
            raise RuntimeError(
                f"Failed to compile OpenVDB bridge:\n{proc.stderr[-600:]}\n{proc2.stderr[-600:]}"
            )
    tmp_so.replace(so_path)
    return so_path


def _load_lib() -> ctypes.CDLL:
    key = str(_BRIDGE_CPP)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    so_path = _compile_bridge()
    lib = ctypes.CDLL(str(so_path))
    lib.a3d_vdb_write_float_grid.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.a3d_vdb_write_float_grid.restype = ctypes.c_int

    lib.a3d_vdb_read_info.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.a3d_vdb_read_info.restype = ctypes.c_int

    lib.a3d_vdb_read_voxels.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.a3d_vdb_read_voxels.restype = ctypes.c_int

    lib.a3d_vdb_sample_world.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.a3d_vdb_sample_world.restype = ctypes.c_int

    _LIB_CACHE[key] = lib
    return lib


def is_available() -> bool:
    try:
        if not Path("/usr/include/openvdb/openvdb.h").is_file():
            return False
        _load_lib()
        return True
    except Exception:
        return False


def write_vdb_float_grid(
    path: str | Path,
    *,
    voxels: dict[tuple[int, int, int], float],
    origin: Iterable[float] = (0.0, 0.0, 0.0),
    voxel_size: float = 0.25,
    grid_name: str = "density",
) -> Path:
    lib = _load_lib()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    orig_arr = np.asarray(list(origin), dtype=np.float32)
    items = [(k, float(v)) for k, v in voxels.items() if float(v) != 0.0]
    count = len(items)
    if count > 0:
        coords_arr = np.asarray([k for k, _ in items], dtype=np.int32).reshape(-1)
        vals_arr = np.asarray([v for _, v in items], dtype=np.float32)
        c_ptr = coords_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        v_ptr = vals_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        c_ptr = ctypes.POINTER(ctypes.c_int32)()
        v_ptr = ctypes.POINTER(ctypes.c_float)()
    rc = lib.a3d_vdb_write_float_grid(
        str(p).encode("utf-8"),
        grid_name.encode("utf-8"),
        ctypes.c_float(float(voxel_size)),
        orig_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        c_ptr,
        v_ptr,
        ctypes.c_int32(count),
    )
    if rc != 0:
        raise RuntimeError(f"OpenVDB write failed for {p} (code {rc})")
    return p


def read_vdb_float_grid(
    path: str | Path,
    *,
    grid_name: str = "density",
) -> tuple[tuple[float, float, float], float, dict[tuple[int, int, int], float]]:
    lib = _load_lib()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"OpenVDB file not found: {p}")
    vs = ctypes.c_float(0.0)
    orig = (ctypes.c_float * 3)()
    count = ctypes.c_int32(0)
    rc = lib.a3d_vdb_read_info(
        str(p).encode("utf-8"),
        grid_name.encode("utf-8"),
        ctypes.byref(vs),
        orig,
        ctypes.byref(count),
    )
    if rc == -5:
        raise ValueError("Expected axis-aligned OpenVDB voxels with uniform scale")
    if rc != 0:
        raise RuntimeError(f"OpenVDB read_info failed for {p} (code {rc})")
    n = int(count.value)
    voxels: dict[tuple[int, int, int], float] = {}
    if n > 0:
        coords_arr = np.empty(n * 3, dtype=np.int32)
        vals_arr = np.empty(n, dtype=np.float32)
        got = lib.a3d_vdb_read_voxels(
            str(p).encode("utf-8"),
            grid_name.encode("utf-8"),
            coords_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            vals_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(n),
        )
        if got < 0:
            raise RuntimeError(f"OpenVDB read_voxels failed for {p} (code {got})")
        coords_2d = coords_arr.reshape(-1, 3)
        for i in range(int(got)):
            voxels[(int(coords_2d[i, 0]), int(coords_2d[i, 1]), int(coords_2d[i, 2]))] = float(vals_arr[i])
    return (float(orig[0]), float(orig[1]), float(orig[2])), float(vs.value), voxels


def sample_vdb_world(
    path: str | Path,
    points_xyz: Iterable[Iterable[float]],
    *,
    grid_name: str = "density",
) -> np.ndarray:
    lib = _load_lib()
    pts = np.asarray(list(points_xyz), dtype=np.float32).reshape(-1, 3)
    n = int(pts.shape[0])
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out
    rc = lib.a3d_vdb_sample_world(
        str(Path(path)).encode("utf-8"),
        grid_name.encode("utf-8"),
        pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int32(n),
    )
    if rc != 0:
        raise RuntimeError(f"OpenVDB sample_world failed for {path} (code {rc})")
    return out
