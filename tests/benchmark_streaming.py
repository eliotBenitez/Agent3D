"""Section 25 full-scale streaming benchmarks, isolated peak RSS per process."""

import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh

from agent3d import Scene
from agent3d.glb_tools import read_glb

CASES = {
    "interior": 1000,
    "equipment": 10000,
    "block": 50000,
    "city": 500000,
    "forest": 1000000,
    "detail": 320000,
}


def fixture(world, case):
    def register(key, mesh):
        world.prototype(key, {"verts": mesh.vertices, "faces": mesh.faces})
        return key

    if case == "interior":
        register("seat", trimesh.creation.box([1, 1, 0.1]))
        register("leg", trimesh.creation.box([0.1, 0.1, 0.7]))
        world.group(
            "chair", {"seat": [[0, 0, 0.75]], "leg": [[x, y, 0.35] for x in (-0.4, 0.4) for y in (-0.4, 0.4)]}
        )
        return "chair"
    if case == "equipment":
        register("shaft", trimesh.creation.cylinder(0.15, 1.5))
        register("flange", trimesh.creation.cylinder(0.55, 0.15))
        world.group("pump", {"shaft": [[0, 0, 0]], "flange": [[0, 0, z] for z in (-0.5, 0.5)]})
        return "pump"
    if case in ("block", "city"):
        register("building", trimesh.creation.box([1, 1, 3]))
        register("roof", trimesh.creation.cone(0.75, 0.55, sections=4))
        world.group("house", {"building": [[0, 0, 1.5]], "roof": [[0, 0, 3]]})
        return "house"
    if case == "forest":
        register("trunk", trimesh.creation.cylinder(0.1, 2, sections=8))
        register("crown", trimesh.creation.cone(0.6, 2, sections=16))
        world.group("tree", {"trunk": [[0, 0, 1]], "crown": [[0, 0, 1]]})
        return "tree"
    return register("boulder", trimesh.creation.icosphere(subdivisions=2, radius=0.65))


def measure(case):
    n = CASES[case]
    width = math.ceil(math.sqrt(n))
    with tempfile.TemporaryDirectory() as d, Scene(d) as scene:
        start = time.perf_counter()
        world = scene.streaming(case, budget_mb=4)
        proto = fixture(world, case)
        rng = np.random.default_rng(42)
        for i in range(0, n, 16384):
            ids = np.arange(i, min(n, i + 16384))
            points = np.column_stack(
                ((ids % width) * 3, (ids // width) * 3, np.zeros(len(ids)), rng.uniform(0.8, 1.2, len(ids)))
            )
            world.put(f"tile{i}", {proto: points})
        saved = time.perf_counter()
        world = scene.streaming(case, budget_mb=4)
        summary = world.summary()
        center = width * 1.5
        full = {
            "at": [center, center, 4 * width],
            "look": [center, center, 0],
            "aspect": 1,
            "far": 5 * width,
            "lod": False,
        }
        stats = world.view(**full)
        viewed = time.perf_counter()
        assert stats["instances"] == summary["instances"] and stats["cache_bytes"] <= summary["budget_bytes"]
        close = []
        for x in (center * 0.5, center * 1.5):
            close.append(world.view(at=[x, center, 20], look=[x, center, 0], aspect=1, far=35))
        moved = time.perf_counter()
        if case == "detail":
            path = Path(d) / "selection.glb"
            world.export_view(path, **full)
            gltf, _ = read_glb(path, mapped=True)
            triangles = 0
            for node in gltf["nodes"]:
                idx = node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]["TRANSLATION"]
                prim = gltf["meshes"][node["mesh"]]["primitives"][0]
                triangles += gltf["accessors"][idx]["count"] * (
                    gltf["accessors"][prim["indices"]]["count"] // 3
                )
            assert triangles == stats["triangles"] and triangles >= 100000000
        return {
            "case": case,
            "objects": n,
            "leaves": stats["instances"],
            "triangles": stats["triangles"],
            "pages": summary["pages"],
            "save_ms": round((saved - start) * 1000, 2),
            "view_ms": round((viewed - saved) * 1000, 2),
            "move_ms": round((moved - viewed) * 1000, 2),
            "close_pages": [s["pages_read"] for s in close],
            "close_bytes": [s["read_bytes"] for s in close],
            "cache_bytes": [stats["cache_bytes"], *(s["cache_bytes"] for s in close)],
            "peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(sys.argv[1])))
    else:
        for name in CASES:
            subprocess.run([sys.executable, __file__, name], check=True)
