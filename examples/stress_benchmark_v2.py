"""Stepped stress benchmark for P3.5 (instancing curve + final/stress real scenes)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from agent3d.glb_tools import write_scene_glb  # noqa: E402
from agent3d.mesh_io import build_mat_dict  # noqa: E402
from agent3d.mesh_stage import _MeshObj  # noqa: E402
from render_mountain_town_v2 import render_camera_batch  # noqa: E402


def _make_cube(s: float = 0.6):
    h = s * 0.5
    v = [
        (-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
        (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h),
    ]
    f = [
        (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
    ]
    return v, f


def bench_instancing_curve() -> list[dict]:
    results = []
    v, f = _make_cube(0.55)
    mat = build_mat_dict("inst", {"color": "#6ea06e", "material": {"roughness": 0.6}})
    doc = {
        "scene": {
            "camera": {"at": [0.0, -45.0, 28.0], "look": [0.0, 0.0, 0.0], "fov": 45.0},
            "world": {"top": "#223344", "horizon": "#667788", "bottom": "#111111", "strength": 1.0},
            "lights": [{"id": "sun", "kind": "sun", "at": [20.0, -15.0, 35.0], "power": 6.0, "color": "#fff2d8"}],
            "render": {"engine": "agent3d_gpu", "tonemap": "aces", "exposure": 0.0, "spp": 4},
        }
    }
    with tempfile.TemporaryDirectory() as td:
        for count in (1, 100, 1000, 5000):
            objs = []
            side = int(math.ceil(math.sqrt(count)))
            for i in range(count):
                row, col = divmod(i, side)
                mo = _MeshObj(f"c_{i}", v, f, mat)
                mo.prototype = "unit_cube"
                mo.translation = ((col - side * 0.5) * 1.1, (row - side * 0.5) * 1.1, 0.0)
                yaw = (i * 0.37) % math.tau
                mo.rotation = (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))
                sc = 0.7 + 0.5 * ((i % 7) / 6.0)
                mo.scale = (sc, sc, sc)
                mo.extras = {"instance_id": i}
                objs.append(mo)
            glb = Path(td) / f"inst_{count}.glb"
            write_scene_glb(objs, glb)
            t0 = time.perf_counter()
            _, meta = render_camera_batch(glb, doc, [("a", doc["scene"]["camera"]), ("b", doc["scene"]["camera"])], (640, 360), 4, env_mode="svgf")
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            mem = meta.get("gpu_memory", {})
            results.append({
                "instances": count,
                "proto_count": int(mem.get("proto_count", 0)),
                "blas_count": int(mem.get("blas_count", 0)),
                "blas_mb": round(float(mem.get("blas_mb", 0.0)), 4),
                "tlas_mb": round(float(mem.get("tlas_mb", 0.0)), 4),
                "total_vram_alloc_mb": round(float(mem.get("total_vram_alloc_mb", 0.0)), 2),
                "median_ms": meta["median_ms"],
                "wall_ms": wall_ms,
            })
            print(f"[inst={count:4d}] blas={results[-1]['blas_count']} blas_mb={results[-1]['blas_mb']:.4f} tlas_mb={results[-1]['tlas_mb']:.4f} ms={results[-1]['median_ms']}")
    return results


def bench_town_projects() -> list[dict]:
    results = []
    for name in ("mountain_town_v2", "mountain_town_v2_stress"):
        proj = ROOT / "projects" / name
        if not (proj / "assembly.json").is_file():
            continue
        rev = json.loads((proj / "assembly.json").read_text())[-1]
        stats = json.loads((proj / "stats.json").read_text())
        doc = rev["spec"]
        glb = proj / rev["file"]
        cam = doc["scene"]["cameras"]["overview"]
        _, meta = render_camera_batch(glb, doc, [("a", cam), ("b", cam)], (1280, 720), 4, env_mode="svgf")
        mem = meta.get("gpu_memory", {})
        rec = {
            "project": name,
            "buildings": stats.get("buildings"),
            "interiors": stats.get("hero_interior_buildings"),
            "trees": stats.get("trees"),
            "active_lights": stats.get("active_analytic_lights"),
            "instanced_triangles": stats.get("instanced_triangles"),
            "glb_size_mb": stats.get("glb_size_mb"),
            "glb_images": stats.get("glb_images"),
            "proto_count": int(mem.get("proto_count", 0)),
            "inst_count": int(mem.get("inst_count", 0)),
            "blas_count": int(mem.get("blas_count", 0)),
            "blas_mb": round(float(mem.get("blas_mb", 0.0)), 3),
            "tlas_mb": round(float(mem.get("tlas_mb", 0.0)), 3),
            "total_vram_alloc_mb": round(float(mem.get("total_vram_alloc_mb", 0.0)), 2),
            "median_ms_1280x720_4spp": meta["median_ms"],
            "light_tree": meta.get("light_tree", {}),
        }
        results.append(rec)
        print(f"[{name}] blas={rec['blas_count']} vram={rec['total_vram_alloc_mb']}MB ms={rec['median_ms_1280x720_4spp']} lt={rec['light_tree']}")
    return results


def main() -> None:
    out_path = ROOT / "renders" / "mountain_town_v2" / "stress_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "instancing_curve": bench_instancing_curve(),
        "town_projects": bench_town_projects(),
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved stress report -> {out_path}")


if __name__ == "__main__":
    main()
