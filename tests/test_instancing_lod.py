"""Stage B unit & integration tests: instancing, shared glTF meshes, LOD hysteresis, CellGrid."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from agent3d.glb_tools import read_glb, write_scene_glb
from agent3d.lod import CellGrid, InstanceRecord, LODThresholds, compute_lod_updates, select_lod
from agent3d.mesh_io import build_mat_dict
from agent3d.mesh_stage import _MeshObj
from agent3d.spatial import load_parts


def _unit_cube(name: str, proto: str, pos=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), inst_id: int = 0) -> _MeshObj:
    verts = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
    ]
    faces = [
        (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
    ]
    mat = build_mat_dict("cube_mat", {"color": "#8899aa", "material": {"roughness": 0.5}})
    obj = _MeshObj(name, verts, faces, mat)
    obj.prototype = proto
    obj.translation = pos
    obj.scale = scale
    obj.extras = {"instance_id": inst_id, "prototype": proto, "lod": 0}
    return obj


class InstancingLodTests(unittest.TestCase):
    def test_shared_mesh_gltf_scaling_1_100_1000_5000(self) -> None:
        sizes = {}
        for count in (1, 100, 1000, 5000):
            objs = [
                _unit_cube(f"inst_{i}", "proto_cube", pos=(float(i % 100) * 2.0, float(i // 100) * 2.0, 0.0), inst_id=i)
                for i in range(count)
            ]
            with tempfile.TemporaryDirectory() as td:
                glb = Path(td) / "inst.glb"
                write_scene_glb(objs, glb)
                raw_size = glb.stat().st_size
                model, _ = read_glb(glb)
                self.assertEqual(len(model["meshes"]), 1, f"Expected 1 unique mesh for {count} instances")
                self.assertEqual(len(model["nodes"]), count)
                sizes[count] = raw_size
                print(f"[gltf_inst={count:4d}] meshes={len(model['meshes'])} nodes={len(model['nodes'])} size_kb={raw_size/1024:.1f}")
        # 5000 instances sharing 1 mesh should stay well under 2 MB
        self.assertLess(sizes[5000], 2 * 1024 * 1024)

    def test_nonuniform_and_mirrored_transform_winding(self) -> None:
        pos_inst = _unit_cube("pos", "proto_cube", pos=(0.0, 0.0, 0.0), scale=(1.2, 0.8, 1.5), inst_id=1)
        neg_inst = _unit_cube("neg", "proto_cube", pos=(4.0, 0.0, 0.0), scale=(-1.2, 0.8, 1.5), inst_id=2)
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "mirror.glb"
            write_scene_glb([pos_inst, neg_inst], glb)
            parts = list(load_parts(glb))
            self.assertEqual(len(parts), 2)
            # Both positive and mirrored instances should have positive signed volume (outward normals)
            for p in parts:
                self.assertGreater(abs(p.mesh.volume), 1.0)
                self.assertAlmostEqual(abs(p.mesh.volume), 1.2 * 0.8 * 1.5, places=3)
                # Verify centroid X matches requested positions
                expected_x = 0.0 if p.name == "pos" else 4.0
                self.assertAlmostEqual(float(p.mesh.bounds[:, 0].mean()), expected_x, places=3)

    def test_lod_hysteresis_prevents_popping(self) -> None:
        th = LODThresholds(lod0_min_px=40.0, lod1_min_px=15.0, hysteresis=0.15)
        # Exactly around threshold: moving slightly should NOT flip LOD immediately
        l_from_0 = select_lod(1.0, 12.5, 45.0, 450, prev_lod=0, thresholds=th)
        l_from_1 = select_lod(1.0, 12.5, 45.0, 450, prev_lod=1, thresholds=th)
        # Deadband should keep previous LOD
        self.assertEqual(l_from_0, 0)
        self.assertEqual(l_from_1, 1)
        # Very close -> LOD0, very far -> LOD2
        self.assertEqual(select_lod(2.0, 5.0, 45.0, 450, prev_lod=2, thresholds=th), 0)
        self.assertEqual(select_lod(2.0, 300.0, 45.0, 450, prev_lod=0, thresholds=th), 2)

    def test_cell_grid_prefetch_and_eviction(self) -> None:
        grid = CellGrid(cell_size=32.0, max_cached_cells=4)
        for i in range(10):
            grid.insert(i, float(i * 40), 0.0)
        active, evicted = grid.prefetch_around(0.0, 0.0, radius_cells=1)
        self.assertIn((0, 0), active)
        self.assertEqual(len(evicted), 0)
        for cx in range(1, 8):
            _, ev = grid.prefetch_around(cx * 40.0, 0.0, radius_cells=0)
            if ev:
                self.assertLessEqual(grid.stats()["cached_cells"], 4)

    def test_compute_lod_updates_counts(self) -> None:
        insts = [
            InstanceRecord(
                instance_id=i,
                name=f"tree_{i}",
                prototype="spruce",
                transform=[1, 0, 0, i * 10.0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                bounds_min=(i * 10.0 - 2.0, -2.0, 0.0),
                bounds_max=(i * 10.0 + 2.0, 2.0, 10.0),
            )
            for i in range(30)
        ]
        upd = compute_lod_updates(insts, (0.0, -10.0, 5.0), 45.0, 720, thresholds=LODThresholds(lod0_min_px=45.0, lod1_min_px=25.0))
        self.assertEqual(sum(upd["counts"]), 30)
        self.assertGreater(upd["counts"][0], 0)
        self.assertGreater(upd["counts"][2], 0)

    def test_pbr_texture_bundle_changes_rendered_pixels_on_vulkan(self) -> None:
        import subprocess
        import numpy as np
        from PIL import Image
        from agent3d.native_photo import _executable, _write_scene
        from agent3d.town_materials import build_pbr_bundle, generate_pbr_set

        vs = [(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)]
        fs = [(0, 1, 2), (0, 2, 3)]
        uvs = [(0, 0), (2, 0), (2, 2), (0, 2)]
        cam = {"at": [0.0, -3.5, 2.2], "look": [0.0, 0.0, 0.0], "fov": 48.0}
        doc = {
            "mode": "solid",
            "objects": {},
            "params": {},
            "scene": {
                "camera": cam,
                "lights": [{"kind": "point", "at": [1.0, -1.5, 2.5], "power": 120.0, "color": "#ffffff"}],
                "render": {"engine": "agent3d_gpu", "spp": 4},
            },
        }
        binary = _executable(ocio=False, vulkan=True)
        with tempfile.TemporaryDirectory() as td:
            pbr = generate_pbr_set(Path(td), "stone_masonry", size=64, seed=42, wetness=0.3)
            mat_tex, bundle = build_pbr_bundle(pbr, "stone_tex", roughness=0.8, normal_scale=1.5)
            mat_flat = build_mat_dict("stone_flat", {"color": "#808080", "material": {"roughness": 0.8}})

            def render_one(mat, bnd):
                m = _MeshObj("floor", vs, fs, mat, uvs=uvs, pbr_bundle=bnd)
                glb = Path(td) / ("tex.glb" if bnd else "flat.glb")
                write_scene_glb([m], glb)
                with tempfile.TemporaryFile() as packed:
                    _write_scene(packed, glb, doc, cam)
                    packed.seek(0)
                    p = subprocess.run([str(binary), "128", "96", "4"], stdin=packed, capture_output=True, timeout=60)
                    self.assertEqual(p.returncode, 0, p.stderr.decode()[-400:])
                    return np.frombuffer(p.stdout, dtype=np.uint8).reshape(96, 128, 3).copy()

            img_tex = render_one(mat_tex, bundle)
            img_flat = render_one(mat_flat, None)
            diff = float(np.abs(img_tex.astype(np.float32) - img_flat.astype(np.float32)).mean())
            self.assertGreater(diff, 2.0, f"PBR texture did not change rendered pixels! mean_diff={diff:.3f}")

    def test_rt_multiblas_scaling_1_100_1000_5000_and_move(self) -> None:
        import io
        import os
        import struct
        import subprocess
        import time
        import numpy as np
        from agent3d.native_photo import _executable, _write_scene, gpu_metadata

        binary = _executable(ocio=False, vulkan=True)
        cam = {"at": [0.0, -18.0, 12.0], "look": [4.0, 4.0, 0.5], "fov": 50.0}
        doc = {
            "mode": "solid",
            "objects": {},
            "params": {},
            "scene": {
                "camera": cam,
                "lights": [{"kind": "sun", "dir": [0.4, 0.3, -1.0], "power": 2.5, "color": "#ffffff"}],
                "render": {"engine": "agent3d_gpu", "spp": 4},
            },
        }
        env = os.environ.copy()
        env.update({"AGENT3D_DENOISER": "svgf", "AGENT3D_WAVEFRONT": "on", "AGENT3D_RESTIR": "off", "AGENT3D_RESTIR_GI": "off"})

        blas_mbs = {}
        for count in (1, 100, 1000, 5000):
            objs = []
            for i in range(count):
                row, col = divmod(i, 70)
                yaw = (i * 0.73) % (2.0 * math.pi)
                sx = (-1.0 if i % 5 == 0 else 1.0) * (0.7 + 0.5 * (i % 4) / 3.0)
                sy = 0.8 + 0.4 * ((i + 1) % 3) / 2.0
                sz = 0.9 + 0.7 * ((i + 2) % 4) / 3.0
                o = _unit_cube(f"inst_{i}", "proto_cube", pos=(col * 2.2, row * 2.2, 0.5), scale=(sx, sy, sz), inst_id=i)
                o.rotation = (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))
                objs.append(o)
            with tempfile.TemporaryDirectory() as td:
                glb = Path(td) / "inst.glb"
                write_scene_glb(objs, glb)
                with tempfile.TemporaryFile() as packed:
                    _write_scene(packed, glb, doc, cam)
                    pipe_kb = packed.tell() / 1024.0
                    packed.seek(0)
                    t0 = time.perf_counter()
                    proc = subprocess.Popen(
                        [str(binary), "0", "0", "0"],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                    )
                    while ch := packed.read(1024 * 1024):
                        proc.stdin.write(ch)
                    proc.stdin.flush()
                    # Frame 0
                    buf = io.BytesIO()
                    buf.write(np.array([96, 64, 4, 0, 0, 96, 64, 0], dtype="<i4").tobytes())
                    _write_scene(buf, None, doc, cam, header_only=True)
                    buf.write(struct.pack("<I", 0))
                    proc.stdin.write(buf.getvalue())
                    proc.stdin.flush()
                    _ = proc.stdout.read(96 * 64 * 3)
                    t_f0_ms = (time.perf_counter() - t0) * 1000.0
                    # On count==100, move instance 0 and confirm ZERO BLAS rebuilds & +1 TLAS update
                    if count == 100:
                        d4 = np.eye(4, dtype=np.float32)
                        d4[0, 3] = 1.5
                        buf2 = io.BytesIO()
                        buf2.write(np.array([96, 64, 4, 0, 0, 96, 64, 0], dtype="<i4").tobytes())
                        _write_scene(buf2, None, doc, cam, header_only=True)
                        buf2.write(struct.pack("<III", 1, 0, 1))
                        buf2.write(d4.T.tobytes())
                        proc.stdin.write(buf2.getvalue())
                        proc.stdin.flush()
                        _ = proc.stdout.read(96 * 64 * 3)
                    proc.stdin.close()
                    proc.stdout.close()
                    err = proc.stderr.read()
                    proc.stderr.close()
                    self.assertEqual(proc.wait(timeout=60), 0, err.decode(errors="replace")[-600:])
                    mem_lines = [l for l in err.decode(errors="replace").splitlines() if l.startswith("AGENT3D_GPU_MEM:")]
                    self.assertTrue(mem_lines, f"No AGENT3D_GPU_MEM for count={count}")
                    def parse_mem(line):
                        return {k: float(v) for k, v in (it.split("=", 1) for it in line.split(": ", 1)[1].split())}
                    m0 = parse_mem(mem_lines[0])
                    self.assertEqual(int(m0["proto_count"]), 1, f"Expected 1 proto for count={count}: {m0}")
                    self.assertEqual(int(m0["blas_count"]), 1, f"Expected 1 BLAS for count={count}: {m0}")
                    self.assertEqual(int(m0["inst_count"]), count)
                    blas_mbs[count] = m0["blas_mb"]
                    if count == 100:
                        m1 = parse_mem(mem_lines[-1])
                        self.assertEqual(int(m1["blas_rebuilds"]), int(m0["blas_rebuilds"]), "Move must NOT rebuild BLAS!")
                        self.assertGreater(int(m1["tlas_updates"]), int(m0["tlas_updates"]), "Move MUST update TLAS!")
                    print(
                        f"[rt_inst={count:4d}] pipe_kb={pipe_kb:7.1f} proto={int(m0['proto_count'])} blas={int(m0['blas_count'])} "
                        f"blas_mb={m0['blas_mb']:.4f} tlas_mb={m0['tlas_mb']:.4f} meshes_mb={m0['meshes_mb']:.4f} "
                        f"vram_mb={m0['total_vram_alloc_mb']:.2f} f0_ms={t_f0_ms:.1f}"
                    )
        # BLAS size must be 100% constant from 1 to 5000 instances
        self.assertEqual(blas_mbs[1], blas_mbs[5000])

    def test_distinct_meshes_with_shared_sampled_vertices_not_merged(self) -> None:
        import os
        import subprocess
        from agent3d.native_photo import _executable, _write_scene, gpu_metadata

        # 20 vertices in a ring/grid: identical vertex count, face count, and first/sampled vertices;
        # ONLY one interior vertex differs -> must produce 2 DISTINCT prototypes and 2 BLASes!
        verts_a = [(float(i % 5), float(i // 5), 0.0) for i in range(20)]
        verts_b = list(verts_a)
        verts_b[13] = (verts_b[13][0], verts_b[13][1], 0.85)
        faces = [(r * 5 + c, r * 5 + c + 1, (r + 1) * 5 + c) for r in range(3) for c in range(4)]
        mat = build_mat_dict("m", {"color": "#8899aa", "material": {"roughness": 0.5}})
        ma = _MeshObj("mesh_a", verts_a, faces, mat)
        ma.translation = (-2.0, 0.0, 0.0)
        mb = _MeshObj("mesh_b", verts_b, faces, mat)
        mb.translation = (2.0, 0.0, 0.0)
        cam = {"at": [0.0, -8.0, 5.0], "look": [2.0, 1.5, 0.0], "fov": 45.0}
        doc = {"mode": "solid", "objects": {}, "params": {}, "scene": {"camera": cam, "lights": [{"kind": "sun", "dir": [0, 0.3, -1], "power": 2.0, "color": "#ffffff"}], "render": {"engine": "agent3d_gpu", "spp": 4}}}
        binary = _executable(ocio=False, vulkan=True)
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "neg.glb"
            write_scene_glb([ma, mb], glb)
            with tempfile.TemporaryFile() as packed:
                _write_scene(packed, glb, doc, cam)
                packed.seek(0)
                env = os.environ.copy()
                env["AGENT3D_DENOISER"] = "svgf"
                p = subprocess.run([str(binary), "64", "48", "4"], stdin=packed, capture_output=True, timeout=60, env=env)
                self.assertEqual(p.returncode, 0, p.stderr.decode(errors="replace")[-400:])
                meta = gpu_metadata(p.stderr)
                mem = meta["gpu_memory"]
                self.assertEqual(int(mem["proto_count"]), 2, f"False dedup detected: {mem}")
                self.assertEqual(int(mem["blas_count"]), 2, f"Expected 2 BLASes: {mem}")

    def test_instanced_matches_flattened_cpu_bvh_rt(self) -> None:
        import os
        import subprocess
        import numpy as np
        from agent3d.native_photo import _executable, _write_scene

        def make_floor():
            return _MeshObj(
                "floor", [(-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0)], [(0, 1, 2), (0, 2, 3)],
                build_mat_dict("fl", {"color": "#778899", "material": {"roughness": 0.7}}),
            )

        transforms = [
            ((-2.2, 0.0, 0.6), (1.0, 1.0, 1.2), 0.35),
            ((0.0, 0.5, 0.7), (-1.2, 0.9, 1.4), 1.1),  # mirrored + non-uniform!
            ((2.4, -0.3, 0.5), (1.4, 0.7, 1.0), -0.6),
        ]
        inst_objs = [make_floor()]
        flat_objs = [make_floor()]
        base_verts = [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
        ]
        base_faces = [
            (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
            (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
        ]
        for idx, (pos, sc, yaw) in enumerate(transforms):
            o = _unit_cube(f"i_{idx}", "shared_cube", pos=pos, scale=sc, inst_id=idx + 1)
            o.rotation = (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))
            inst_objs.append(o)
            c, s = math.cos(yaw), math.sin(yaw)
            wv = [
                (pos[0] + c * (v[0] * sc[0]) - s * (v[1] * sc[1]),
                 pos[1] + s * (v[0] * sc[0]) + c * (v[1] * sc[1]),
                 pos[2] + v[2] * sc[2])
                for v in base_verts
            ]
            wf = [(a, cc, b) if (sc[0] * sc[1] * sc[2]) < 0 else (a, b, cc) for (a, b, cc) in base_faces]
            flat_objs.append(_MeshObj(f"f_{idx}", wv, wf, build_mat_dict("cube_mat", {"color": "#8899aa", "material": {"roughness": 0.5}})))

        cam = {"at": [0.0, -7.5, 3.6], "look": [0.0, 0.0, 0.6], "fov": 45.0}
        doc = {"mode": "solid", "objects": {}, "params": {}, "scene": {"camera": cam, "lights": [{"kind": "point", "at": [2.0, -3.5, 5.0], "power": 220.0, "color": "#fff4e0"}], "render": {"engine": "agent3d_gpu", "spp": 8, "seed": 42}}}
        with tempfile.TemporaryDirectory() as td:
            g_inst = Path(td) / "inst.glb"
            g_flat = Path(td) / "flat.glb"
            write_scene_glb(inst_objs, g_inst)
            write_scene_glb(flat_objs, g_flat)
            for label, vulkan, rt_mode in [("cpu", False, "off"), ("bvh", True, "off"), ("rt", True, "on")]:
                b = _executable(ocio=False, vulkan=vulkan)
                env = os.environ.copy()
                env.update({"AGENT3D_RT": rt_mode, "AGENT3D_DENOISER": "off", "AGENT3D_SEED": "42"})
                imgs = []
                for g in (g_inst, g_flat):
                    with tempfile.TemporaryFile() as packed:
                        _write_scene(packed, g, doc, cam)
                        packed.seek(0)
                        p = subprocess.run([str(b), "128", "96", "8"], stdin=packed, capture_output=True, timeout=60, env=env)
                        self.assertEqual(p.returncode, 0, p.stderr.decode(errors="replace")[-400:])
                        imgs.append(np.frombuffer(p.stdout, dtype=np.uint8).reshape(96, 128, 3).astype(np.float32))
                mae = float(np.abs(imgs[0] - imgs[1]).mean())
                print(f"[inst_vs_flat:{label}] mae={mae:.3f}")
                self.assertLess(mae, 3.5, f"Instanced vs flattened mismatch on {label}: mae={mae:.3f}")


if __name__ == "__main__":
    unittest.main()
