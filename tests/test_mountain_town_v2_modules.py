"""Unit tests for Stage D/E/F/G reusable modules (terrain, town_arch, foliage, timeline, validator, PBR materials)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent3d.foliage import build_shrub_prototype, build_tree_prototype
from agent3d.scene_validator import bounded_autofix_loop, validate_project
from agent3d.terrain import (
    WEATHER_PRESETS,
    alpine_height_base,
    apply_thermal_erosion,
    biome_for_sample,
    rain_particle_position,
    river_surface_height,
    wind_offset,
)
from agent3d.timeline import evaluate_demo_camera, evaluate_town_state, evaluate_vehicle
from agent3d.town_arch import BUILDING_FAMILIES, build_building_prototype, stable_seed
from agent3d.town_materials import generate_pbr_set


class MountainTownV2ModulesTests(unittest.TestCase):
    def test_hierarchical_seed_independence(self) -> None:
        s1 = stable_seed(42, "district", 1, 5)
        s2 = stable_seed(42, "district", 1, 6)
        s1_again = stable_seed(42, "district", 1, 5)
        self.assertEqual(s1, s1_again)
        self.assertNotEqual(s1, s2)

    def test_all_building_families_and_lods(self) -> None:
        for fam in BUILDING_FAMILIES:
            t_l0 = build_building_prototype(fam, lod=0, interior_kind="cafe" if fam == "cafe_shop" else None)[0].tri_count()
            t_l1 = build_building_prototype(fam, lod=1)[0].tri_count()
            t_l2 = build_building_prototype(fam, lod=2)[0].tri_count()
            self.assertGreater(t_l0, t_l2, f"Expected LOD0 > LOD2 tris for {fam}")
            self.assertGreater(t_l1, 0)

    def test_foliage_species_and_lods(self) -> None:
        for sp in ("spruce", "pine", "larch"):
            c0 = build_tree_prototype(sp, lod=0).tri_count()
            c1 = build_tree_prototype(sp, lod=1).tri_count()
            c2 = build_tree_prototype(sp, lod=2).tri_count()
            self.assertGreater(c0, c1)
            self.assertGreater(c1, c2)
        self.assertGreater(build_shrub_prototype(0).tri_count(), 0)

    def test_terrain_erosion_and_biomes(self) -> None:
        grid = np.array([[alpine_height_base(x, y) for x in np.linspace(-40, 40, 17)] for y in np.linspace(-40, 40, 17)], dtype=np.float32)
        eroded = apply_thermal_erosion(grid, 5.0, iterations=4)
        self.assertEqual(eroded.shape, grid.shape)
        self.assertTrue(np.isfinite(eroded).all())
        self.assertEqual(biome_for_sample(0, 0, 28.0, 0.2), "terrain_snow")
        self.assertEqual(biome_for_sample(0, 0, 4.0, 0.9), "terrain_rock")
        self.assertEqual(biome_for_sample(0, 0, 0.2, 0.1), "terrain_wet_bank")

    def test_weather_rain_shelter_and_wind(self) -> None:
        self.assertEqual(set(WEATHER_PRESETS), {"dry_day", "rainy_dusk", "night"})
        # Rain clipped under roof
        p_open = rain_particle_position(1, 0.5, (-10, 10, -10, 10), 20.0, 0.5, shelter_fn=lambda x, y: None)
        self.assertIsNotNone(p_open)
        p_roof = rain_particle_position(1, 0.5, (-10, 10, -10, 10), 20.0, 0.5, shelter_fn=lambda x, y: 100.0)
        self.assertIsNone(p_roof)
        w0 = wind_offset(1.0, 2.0, 5.0, 0.0, 0.5)
        w1 = wind_offset(1.0, 2.0, 5.0, 1.0, 0.5)
        self.assertNotEqual(w0, w1)
        self.assertNotEqual(river_surface_height(0, 0, 0.0), river_surface_height(0, 0, 0.8))

    def test_weather_transition_idempotent(self) -> None:
        from agent3d.terrain import apply_weather_to_doc

        doc = {
            "imports": {
                "road_wet": {"color": "#22262d", "material": {"roughness": 0.16, "clearcoat": 0.8}},
                "terrain_grass": {"color": "#263826", "material": {"roughness": 0.68, "clearcoat": 0.25}},
                "terrain_rock": {"color": "#3a3f46", "material": {"roughness": 0.54, "clearcoat": 0.38}},
                "rain_streak": {"color": "#aabbcc", "material": {"transmission": 0.7}},
            },
            "scene": {
                "world": {"top": "#000000", "horizon": "#111111", "bottom": "#000000", "strength": 0.8, "mist": {"density": 0.008, "color": "#445566"}},
                "lights": [
                    {"id": "sun", "kind": "sun", "at": [1, 2, 3], "power": 4.0, "color": "#ffffff"},
                    {"id": "lamp1", "kind": "point", "at": [0, 0, 4], "power": 58.0, "color": "#ffddaa"},
                ],
                "render": {"exposure": 0.2},
            },
        }
        d1 = apply_weather_to_doc(doc, "dry_day")
        d2 = apply_weather_to_doc(d1, "dry_day")
        d3 = apply_weather_to_doc(d2, "rainy_dusk")
        d4 = apply_weather_to_doc(d3, "dry_day")
        # Repeated dry_day must NOT decay lamp power (was 58 -> 6.96 -> 0.84 before fix!)
        self.assertEqual(d1["scene"]["lights"][1]["power"], d2["scene"]["lights"][1]["power"])
        self.assertEqual(d1["scene"]["lights"][1]["power"], d4["scene"]["lights"][1]["power"])
        self.assertEqual(d3["scene"]["lights"][1]["power"], 58.0)
        self.assertEqual(d1["scene"]["weather"]["rain_intensity"], 0.0)
        self.assertGreater(d3["scene"]["weather"]["rain_intensity"], 0.5)
        self.assertEqual(d1["imports"]["road_wet"]["material"]["roughness"], d4["imports"]["road_wet"]["material"]["roughness"])
        # Terrain must NEVER be hidden in dry_day; rain_streak MUST toggle cleanly
        self.assertFalse(d1["imports"]["terrain_grass"].get("hidden", False))
        self.assertFalse(d1["imports"]["terrain_rock"].get("hidden", False))
        self.assertTrue(d1["imports"]["rain_streak"]["hidden"])
        self.assertFalse(d3["imports"]["rain_streak"]["hidden"])
        # Dry-built doc with NO rain_streak must synthesize rain_streak GLB when switching to rainy_dusk
        with tempfile.TemporaryDirectory() as td:
            dry_only = {
                "imports": {
                    "terrain_grass": {"color": "#263826", "material": {"roughness": 0.68}},
                },
                "scene": {"world": {}, "lights": [], "render": {}},
            }
            wet = apply_weather_to_doc(dry_only, "rainy_dusk", project_dir=Path(td))
            self.assertIn("rain_streak", wet["imports"])
            self.assertFalse(wet["imports"]["rain_streak"]["hidden"])
            self.assertTrue((Path(td) / wet["imports"]["rain_streak"]["file"]).is_file())

    def test_timeline_determinism_and_vehicle_motion(self) -> None:
        s_a = evaluate_town_state(2.5)
        s_b = evaluate_town_state(2.5)
        self.assertEqual(s_a, s_b)
        v0 = evaluate_vehicle(0, 0.0)
        v1 = evaluate_vehicle(0, 1.0)
        self.assertNotEqual(v0["y"], v1["y"])
        self.assertNotEqual(v0["wheel_angle"], v1["wheel_angle"])
        cam0 = evaluate_demo_camera(0, 300)
        cam299 = evaluate_demo_camera(299, 300)
        self.assertNotEqual(cam0["at"], cam299["at"])

    def test_pbr_texture_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = generate_pbr_set(Path(td), "pine_needles", size=64, seed=42, wetness=0.8)
            self.assertTrue(res["has_alpha_mask"])
            for p in res["files"].values():
                self.assertTrue(Path(p).is_file())
            res_cob = generate_pbr_set(Path(td), "cobble_wet", size=64, seed=42, wetness=0.9)
            self.assertFalse(res_cob["has_alpha_mask"])

    def test_validator_and_bounded_autofix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            doc = {
                "scene": {
                    "lights": [
                        {"id": "l1", "kind": "point", "at": [1.0, 2.0, 3.0], "power": 15000.0, "color": "#ffffff"},
                        {"id": "l2", "kind": "point", "at": [1.0, 2.0, 3.0], "power": 15000.0, "color": "#ffffff"},
                    ]
                }
            }
            rep = validate_project(proj, doc, {"buildings": 10, "hero_interior_buildings": 4})
            types = {i["type"] for i in rep["issues"]}
            self.assertIn("duplicate_light", types)
            self.assertIn("overexposed_light", types)
            fixed = bounded_autofix_loop(proj, doc, {"buildings": 10, "hero_interior_buildings": 4})
            self.assertEqual(len(fixed["draft_doc"]["scene"]["lights"]), 1)
            self.assertEqual(fixed["draft_doc"]["scene"]["lights"][0]["power"], 5000.0)

    def test_benchmark_run_signature_invalidation(self) -> None:
        import sys
        examples_dir = Path(__file__).resolve().parent.parent / "examples"
        if str(examples_dir) not in sys.path:
            sys.path.insert(0, str(examples_dir))
        from benchmark_mountain_town import compute_run_signature

        env_meta = {"source_hashes": {"a.py": "111"}}
        cfg = {"glb_sha256": "aaa", "seed": 42, "spp": 8}
        cams = [{"at": [0, 0, 1], "look": [0, 1, 1]}]
        s1 = compute_run_signature(cfg, env_meta, cams, ["svgf"])
        s2 = compute_run_signature(cfg, env_meta, cams, ["svgf"])
        s_seed = compute_run_signature({**cfg, "seed": 99}, env_meta, cams, ["svgf"])
        s_cam = compute_run_signature(cfg, env_meta, [{"at": [1, 0, 1], "look": [0, 1, 1]}], ["svgf"])
        s_src = compute_run_signature(cfg, {"source_hashes": {"a.py": "222"}}, cams, ["svgf"])
        self.assertEqual(s1["sha256"], s2["sha256"])
        self.assertNotEqual(s1["sha256"], s_seed["sha256"])
        self.assertNotEqual(s1["sha256"], s_cam["sha256"])
        self.assertNotEqual(s1["sha256"], s_src["sha256"])

    def test_dynamic_lod_stream_forward_back_and_eviction(self) -> None:
        from agent3d.lod import CellGrid, InstanceRecord, LODThresholds, stream_frame

        grid = CellGrid(cell_size=24.0, max_cached_cells=4)
        insts = []
        for i in range(40):
            x = float(i * 12.0)
            cell = grid.insert(i, x, 0.0, est_bytes=4096)
            insts.append(InstanceRecord(
                instance_id=i, name=f"t_{i}", prototype="spruce",
                transform=[1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                bounds_min=(x - 2.0, -2.0, 0.0), bounds_max=(x + 2.0, 2.0, 10.0),
                cell=cell,
            ))
        th = LODThresholds(lod0_min_px=42.0, lod1_min_px=14.0, hysteresis=0.15)
        # Forward-and-back sweep + boundary dwell at 450p and 1080p
        traj = [(float(k * 20), 0.0, 5.0) for k in range(12)] + [(float(k * 20), 0.0, 5.0) for k in range(11, -1, -1)]
        logs_450 = [stream_frame(insts, c, 45.0, 450, grid, radius_cells=1, thresholds=th) for c in traj]
        lod_450_end = [r.active_lod for r in insts]
        # Sharp jump to far end at 1080p: higher resolution selects more LOD0 detail than 450p!
        s_1080 = stream_frame(insts, (0.0, 0.0, 5.0), 45.0, 1080, grid, radius_cells=1, thresholds=th)
        st = grid.stats()
        self.assertGreater(st["loads"], 4)
        self.assertGreater(st["hits"], 0)
        self.assertGreater(st["evictions"], 0)
        self.assertGreater(st["freed_bytes"], 0)
        self.assertLessEqual(st["cached_cells"], 4)
        # 1080p must promote more objects to LOD0 than 450p at the same camera position
        self.assertGreaterEqual(s_1080["lod_counts"][0], logs_450[-1]["lod_counts"][0])
        self.assertEqual(len(lod_450_end), 40)

    def test_mipmap_alpha_coverage_preservation(self) -> None:
        from agent3d.town_materials import generate_mipmaps

        rng = np.random.default_rng(42)
        rgba = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba[:, :, 0] = 40
        rgba[:, :, 1] = 95
        rgba[:, :, 2] = 50
        # Sparse needle pattern with ~45% coverage
        mask = rng.random((128, 128)) < 0.45
        rgba[:, :, 3] = np.where(mask, 255, 0).astype(np.uint8)
        mips = generate_mipmaps(rgba, is_srgb=True, alpha_cutoff=0.5)
        self.assertEqual(len(mips), 8)  # 128 -> 64 -> ... -> 1
        cov0 = float(np.mean(mips[0][:, :, 3] >= 128))
        for lvl in range(1, 5):  # 64x64 .. 8x8
            cov = float(np.mean(mips[lvl][:, :, 3] >= 128))
            self.assertLess(abs(cov - cov0), 0.12, f"Mip level {lvl} alpha coverage drifted: {cov0:.3f} -> {cov:.3f}")

    def test_blocked_door_negative_and_clean_walkability(self) -> None:
        from agent3d.glb_tools import write_scene_glb
        from agent3d.mesh_io import build_mat_dict
        from agent3d.mesh_stage import _MeshObj
        from agent3d.scene_validator import verify_interior_walkability
        from agent3d.town_arch import build_building_prototype

        arch, _ = build_building_prototype("cafe_shop", width=7.0, depth=5.6, floors=2, lod=0, interior_kind="cafe", seed=42)
        interiors = [{
            "id": "test_cafe", "family": "cafe_shop", "interior": "cafe",
            "doorway": {
                "door_center": [0.0, -2.68, 1.0],
                "outside": [0.0, -4.0, 0.16],
                "inside": [0.0, -1.0, 0.16],
                "floor_z": 0.16,
            },
        }]
        with tempfile.TemporaryDirectory() as td:
            objs_base = [
                _MeshObj(f"b_{mn}", vs, fs, build_mat_dict(mn, {"color": "#888888"}), uvs=uvs)
                for mn, (vs, uvs, fs) in arch.buckets.items() if fs
            ]
            # Ground/stoop slab under the doorway route for solid footing verification
            ground_verts = [(-2.0, -5.0, 0.14), (2.0, -5.0, 0.14), (2.0, 0.0, 0.14), (-2.0, 0.0, 0.14)]
            ground_faces = [(0, 1, 2), (0, 2, 3)]
            ground_obj = _MeshObj("stoop_ground", ground_verts, ground_faces, build_mat_dict("stone", {"color": "#666666"}))
            objs_clean = objs_base + [ground_obj]
            g_clean = Path(td) / "clean.glb"
            write_scene_glb(objs_clean, g_clean)
            rep_clean = verify_interior_walkability(g_clean, interiors)
            self.assertEqual(rep_clean["verified_accessible_count"], 1, rep_clean)
            self.assertTrue(rep_clean["interiors"][0]["supported"])

            # Negative fixture 1: solid glass pane blocking the doorway!
            glass_verts = [(-0.8, -2.8, 0.0), (0.8, -2.8, 0.0), (0.8, -2.8, 2.2), (-0.8, -2.8, 2.2)]
            glass_faces = [(0, 1, 2), (0, 2, 3)]
            objs_blk = objs_clean + [_MeshObj("blocker_glass", glass_verts, glass_faces, build_mat_dict("glass", {"color": "#d6ecfa", "material": {"transmission": 0.9}}))]
            g_blk = Path(td) / "blocked.glb"
            write_scene_glb(objs_blk, g_blk)
            rep_blk = verify_interior_walkability(g_blk, interiors)
            self.assertEqual(rep_blk["verified_accessible_count"], 0)
            self.assertIn("glass", str(rep_blk["interiors"][0]["blocked_by"]))

            # Negative fixture 2: horizontal bar across doorway at z=0.65..0.85 (must be caught by volumetric SAT)
            bar_verts = [(-0.8, -2.8, 0.65), (0.8, -2.8, 0.65), (0.8, -2.8, 0.85), (-0.8, -2.8, 0.85)]
            bar_faces = [(0, 1, 2), (0, 2, 3)]
            objs_bar = objs_clean + [_MeshObj("blocker_bar", bar_verts, bar_faces, build_mat_dict("iron", {"color": "#333333"}))]
            g_bar = Path(td) / "bar.glb"
            write_scene_glb(objs_bar, g_bar)
            rep_bar = verify_interior_walkability(g_bar, interiors)
            self.assertEqual(rep_bar["verified_accessible_count"], 0)
            self.assertIn("iron", str(rep_bar["interiors"][0]["blocked_by"]))

            # Negative fixture 3: missing footing/ground under outside approach
            g_nosup = Path(td) / "nosupport.glb"
            write_scene_glb(objs_base, g_nosup)
            rep_nosup = verify_interior_walkability(g_nosup, interiors)
            self.assertEqual(rep_nosup["verified_accessible_count"], 0)
            self.assertFalse(rep_nosup["interiors"][0]["supported"])

    def test_validator_preserves_distinct_colocated_lights_and_rolls_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            # Two DISTINCT lamps sharing the exact same coordinate (different power & color) -> MUST NOT be deduplicated!
            doc_distinct = {
                "scene": {
                    "lights": [
                        {"id": "warm_bulb", "kind": "point", "at": [1.0, 2.0, 3.0], "power": 80.0, "color": "#ffcc88"},
                        {"id": "cool_fill", "kind": "point", "at": [1.0, 2.0, 3.0], "power": 35.0, "color": "#88bbff"},
                    ]
                }
            }
            rep = validate_project(proj, doc_distinct, {"buildings": 10, "hero_interior_buildings": 4})
            self.assertEqual([i for i in rep["issues"] if i["type"] == "duplicate_light"], [])
            fixed = bounded_autofix_loop(proj, doc_distinct, {"buildings": 10, "hero_interior_buildings": 4})
            self.assertEqual(len(fixed["draft_doc"]["scene"]["lights"]), 2)

            # Two co-located lights with identical power & color but DIFFERENT size -> MUST NOT be deduplicated!
            doc_diff_size = {
                "scene": {
                    "lights": [
                        {"id": "small_bulb", "kind": "point", "at": [1.0, 1.0, 1.0], "power": 50.0, "color": "#ffffff", "size": 0.05},
                        {"id": "large_globe", "kind": "point", "at": [1.0, 1.0, 1.0], "power": 50.0, "color": "#ffffff", "size": 0.75},
                    ]
                }
            }
            rep_sz = validate_project(proj, doc_diff_size, {"buildings": 10, "hero_interior_buildings": 4})
            self.assertEqual([i for i in rep_sz["issues"] if i["type"] == "duplicate_light"], [])
            fixed_sz = bounded_autofix_loop(proj, doc_diff_size, {"buildings": 10, "hero_interior_buildings": 4})
            self.assertEqual(len(fixed_sz["draft_doc"]["scene"]["lights"]), 2)

            # Stress shortfall check properly flags low stats
            rep_short = validate_project(proj, doc_distinct, {"profile": "stress", "buildings": 10, "hero_interior_buildings": 2, "trees": 100, "instanced_triangles": 1000, "active_analytic_lights": 2})
            self.assertGreater(rep_short["categories"]["profile_shortfall"], 0)

            # Rollback when candidate fix regresses
            doc_over = {"scene": {"lights": [{"id": "big", "kind": "point", "at": [0, 0, 2], "power": 15000.0}]}}
            call_count = {"n": 0}
            def bad_render(d):
                call_count["n"] += 1
                img_p = proj / f"r_{call_count['n']}.png"
                from PIL import Image
                val = 80 if call_count["n"] == 1 else 2  # simulate dark regression after fix!
                Image.fromarray(np.full((16, 16, 3), val, dtype=np.uint8)).save(img_p)
                return {"overview": img_p}
            res_rb = bounded_autofix_loop(proj, doc_over, {"buildings": 10, "hero_interior_buildings": 4}, verify_render_fn=bad_render)
            self.assertEqual(res_rb["draft_doc"]["scene"]["lights"][0]["power"], 15000.0)
            self.assertEqual(res_rb["audit_log"][-1]["action"], "rolled_back")

    def test_gpu_lod_switch_absolute_move_and_zero_id(self) -> None:
        import io
        import struct
        import subprocess
        import sys
        from agent3d.glb_tools import write_scene_glb
        from agent3d.mesh_io import build_mat_dict
        from agent3d.mesh_stage import _MeshObj
        from agent3d.native_photo import _executable, _write_scene, gpu_metadata, inspect_glb_primitives

        # Check _logical_id preserves instance_id == 0
        examples_dir = Path(__file__).resolve().parent.parent / "examples"
        if str(examples_dir) not in sys.path:
            sys.path.insert(0, str(examples_dir))
        from render_mountain_town_v2 import render_camera_batch

        # Build two distinct prototypes: small cube (proto 0) and wide flat box (proto 1)
        def make_box(sx, sy, sz):
            hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
            v = [
                (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
            ]
            f = [
                (0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7),
                (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
                (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
            ]
            return v, f

        v0, f0 = make_box(0.8, 0.8, 0.8)
        v1, f1 = make_box(2.4, 2.4, 2.4)
        m0 = _MeshObj("inst_zero", v0, f0, build_mat_dict("c0", {"color": "#e04040"}))
        m0.prototype = "small"
        m0.extras = {"instance_id": 0}
        m1 = _MeshObj("anchor_large", v1, f1, build_mat_dict("c1", {"color": "#40e040"}))
        m1.prototype = "large"
        m1.translation = (0.0, 0.0, -50.0)
        m1.extras = {"instance_id": 1, "a3d_hidden": True}
        m2 = _MeshObj("floor", *make_box(12.0, 12.0, 0.2), build_mat_dict("fl", {"color": "#888888"}))
        m2.translation = (0.0, 0.0, -0.6)

        doc = {
            "scene": {
                "camera": {"at": [0.0, -6.0, 2.5], "look": [0.0, 0.0, 0.0], "fov": 45.0},
                "world": {"top": "#223344", "horizon": "#667788", "bottom": "#111111", "strength": 1.0},
                "lights": [{"id": "sun", "kind": "sun", "at": [4.0, -4.0, 8.0], "power": 6.0, "color": "#ffffff"}],
                "render": {"engine": "agent3d_gpu", "tonemap": "aces", "exposure": 0.0, "spp": 4},
            }
        }
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "lod_test.glb"
            write_scene_glb([m0, m1, m2], glb)
            info = inspect_glb_primitives(glb)
            self.assertEqual(info["proto_count"], 3)
            p0 = next(p for p in info["primitives"] if p["name"] == "inst_zero")
            p1 = next(p for p in info["primitives"] if p["name"] == "anchor_large")
            # Frame 0: original small cube; Frame 1: switch to large proto (flags=4); Frame 2: absolute move (flags=8)
            w_moved = np.eye(4, dtype=np.float32)
            w_moved[0, 3] = 2.0
            updates = [
                [],
                [(p0["mesh_idx"], 4, (p1["proto_id"], 0))],
                [(p0["mesh_idx"], 8, w_moved)],
            ]
            cams = [("f0", doc["scene"]["camera"]), ("f1", doc["scene"]["camera"]), ("f2", doc["scene"]["camera"])]
            imgs, meta = render_camera_batch(glb, doc, cams, (128, 96), 4, None, env_mode="svgf", per_frame_updates=updates)
            diff_lod = float(np.abs(imgs[1].astype(np.float32) - imgs[0].astype(np.float32)).mean())
            diff_move = float(np.abs(imgs[2].astype(np.float32) - imgs[1].astype(np.float32)).mean())
            self.assertGreater(diff_lod, 1.0, f"GPU LOD switch (flags=4) did not change pixels: {diff_lod}")
            self.assertGreater(diff_move, 1.0, f"GPU absolute move (flags=8) did not change pixels: {diff_move}")
            mem = meta.get("gpu_memory", {})
            self.assertEqual(int(mem.get("blas_rebuilds", -1)), 3, mem)
            self.assertGreaterEqual(int(mem.get("tlas_updates", 0)), 3, mem)

    def test_gpu_incremental_light_tree_update(self) -> None:
        import copy
        import io
        import struct
        import subprocess
        from agent3d.glb_tools import write_scene_glb
        from agent3d.mesh_io import build_mat_dict
        from agent3d.mesh_stage import _MeshObj
        from agent3d.native_photo import _executable, _write_scene, gpu_metadata

        v = [(-4.0, -4.0, 0.0), (4.0, -4.0, 0.0), (4.0, 4.0, 0.0), (-4.0, 4.0, 0.0)]
        f = [(0, 1, 2), (0, 2, 3)]
        floor = _MeshObj("floor", v, f, build_mat_dict("fl", {"color": "#888888"}))
        lights = [
            {"id": f"l_{i}", "kind": "point", "at": [-3.0 + (i % 8) * 0.85, -2.0 + (i // 8) * 1.2, 2.0], "power": 25.0, "color": "#ffddaa", "size": 0.15}
            for i in range(32)
        ]
        doc = {
            "scene": {
                "camera": {"at": [0.0, -6.0, 3.0], "look": [0.0, 0.0, 0.0], "fov": 45.0},
                "world": {"top": "#111111", "horizon": "#111111", "bottom": "#000000", "strength": 0.2},
                "lights": lights,
                "render": {"engine": "agent3d_gpu", "tonemap": "aces", "exposure": 0.0, "spp": 4},
            }
        }
        doc2 = copy.deepcopy(doc)
        doc2["scene"]["lights"][5]["power"] = 180.0
        doc2["scene"]["lights"][5]["at"] = [1.5, 0.5, 1.5]

        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "lt_test.glb"
            write_scene_glb([floor], glb)
            binary = _executable(ocio=False, vulkan=True)
            with tempfile.TemporaryFile() as packed:
                _write_scene(packed, glb, doc, doc["scene"]["camera"])
                packed.seek(0)
                proc = subprocess.Popen([str(binary), "0", "0", "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                proc.stdin.write(packed.read())
                proc.stdin.flush()
            try:
                out_chunks = []
                for d_frame in (doc, doc2):
                    buf = io.BytesIO()
                    buf.write(np.array([96, 64, 4, 0, 0, 96, 64, 0], dtype="<i4").tobytes())
                    _write_scene(buf, None, d_frame, d_frame["scene"]["camera"], header_only=True)
                    buf.write(struct.pack("<I", 0))
                    proc.stdin.write(buf.getvalue())
                    proc.stdin.flush()
                    out_chunks.append(proc.stdout.read(96 * 64 * 3))
                proc.stdin.close()
                stderr = proc.stderr.read()
                proc.stdout.close()
                proc.stderr.close()
                proc.wait(timeout=60)
            finally:
                if proc.poll() is None:
                    proc.kill()
            self.assertEqual(len(out_chunks[0]), 96 * 64 * 3)
            self.assertEqual(len(out_chunks[1]), 96 * 64 * 3)
            meta = gpu_metadata(stderr)
            lt = meta.get("light_tree", {})
            self.assertGreaterEqual(lt.get("incremental", 0), 1, meta)
            self.assertEqual(lt.get("full", 0), 1, meta)

    def test_independent_buildings_linked_vehicles_boats_rain(self) -> None:
        import json
        import sys
        examples_dir = Path(__file__).resolve().parent.parent / "examples"
        if str(examples_dir) not in sys.path:
            sys.path.insert(0, str(examples_dir))
        import mountain_town_v2
        from agent3d.glb_tools import read_glb
        from render_mountain_town_v2 import _build_dynamic_world_updates
        from agent3d.native_photo import inspect_glb_primitives

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "mt_prev"
            from agent3d.assembly import execute_scene
            doc, _ = mountain_town_v2.build_v2(proj, profile="preview")
            execute_scene(proj, "apply", doc, expected=0)
            hist = json.loads((proj / "assembly.json").read_text())
            glb = proj / hist[-1]["file"]
            model, _ = read_glb(glb)
            nodes = model.get("nodes") or []
            bldg_ids = {(n.get("extras") or {}).get("building_id") for n in nodes if (n.get("extras") or {}).get("building_id")}
            self.assertGreaterEqual(len(bldg_ids), 78)
            rain_layers = {(n.get("extras") or {}).get("rain_layer") for n in nodes if "rain_layer" in (n.get("extras") or {})}
            self.assertEqual(len(rain_layers), 6)
            boat_ids = {(n.get("extras") or {}).get("boat_id") for n in nodes if (n.get("extras") or {}).get("part") == "boat"}
            self.assertEqual(boat_ids, {0, 1})
            # Check linked vehicle parts stay rigidly locked with zero drift across 30 frames while wheels rotate
            info = inspect_glb_primitives(glb)
            cam0 = hist[-1]["spec"]["scene"]["camera"]
            cams = [(f"f{i}", cam0) for i in range(15)]
            updates, _, _ = _build_dynamic_world_updates(info, cams, 270, dt=1.0 / 15.0)
            prims_by_idx = {p["mesh_idx"]: p for p in info["primitives"]}
            f_end = {midx: payload for midx, flg, payload in updates[-1] if flg == 8}
            # Check car_0 body vs car_0_wheel_fl distance equals sqrt(0.92^2 + 1.3^2 + 0.36^2)
            c0_body_idx = next(p["mesh_idx"] for p in info["primitives"] if p["extras"].get("vehicle_id") == 0 and p["extras"].get("part") == "body")
            c0_wfl_idx = next(p["mesh_idx"] for p in info["primitives"] if p["extras"].get("vehicle_id") == 0 and p["extras"].get("part") == "wheel" and p["extras"].get("wheel") == "fl")
            p_body = f_end[c0_body_idx][:3, 3]
            p_wheel = f_end[c0_wfl_idx][:3, 3]
            expected_dist = float(np.sqrt(0.92**2 + 1.3**2 + 0.36**2))
            self.assertAlmostEqual(float(np.linalg.norm(p_wheel - p_body)), expected_dist, places=4)
            # Check wheel rotation actually changed relative to body orientation
            self.assertGreater(float(np.linalg.norm(f_end[c0_wfl_idx][:3, :3] - f_end[c0_body_idx][:3, :3])), 0.1)

    def test_sdk_move_rebuild_region_diagnostics_and_render_autofix(self) -> None:
        import json
        import sys
        from PIL import Image
        examples_dir = Path(__file__).resolve().parent.parent / "examples"
        if str(examples_dir) not in sys.path:
            sys.path.insert(0, str(examples_dir))
        import mountain_town_v2
        from agent3d.assembly import execute_scene
        from agent3d.glb_tools import read_glb
        from agent3d.sdk import Scene

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "p2_town"
            proj.mkdir()
            doc, _ = mountain_town_v2.build_v2(proj, profile="preview", seed=91)
            execute_scene(proj, "apply", doc, expected=0)
            g0 = proj / json.loads((proj / "assembly.json").read_text())[-1]["file"]
            m0, _ = read_glb(g0)
            t0_before = [nd.get("translation") for nd in m0["nodes"] if (nd.get("extras") or {}).get("instance_id") == 0]
            self.assertGreater(len(t0_before), 0)

            with Scene(proj) as sc:
                # P2.1: real instance move
                mv = sc.move_instance(0, delta=[2.0, -1.5, 0.0], import_name="trees_instanced")
                self.assertGreaterEqual(mv["moved_nodes"], 1)
                g1 = proj / json.loads((proj / "assembly.json").read_text())[-1]["file"]
                m1, _ = read_glb(g1)
                t0_after = [nd.get("translation") for nd in m1["nodes"] if (nd.get("extras") or {}).get("instance_id") == 0]
                self.assertAlmostEqual(t0_after[0][0] - t0_before[0][0], 2.0, places=3)
                # Z-up dy = -1.5 -> glTF dz = +1.5
                self.assertAlmostEqual(t0_after[0][2] - t0_before[0][2], 1.5, places=3)

                # P2.2: rebuild existing building in-place by ID
                brecs = json.loads((proj / "buildings.json").read_text())
                bid = brecs[2]["id"]
                rb = sc.rebuild_building(bid, floors=3, wall_mat="wall_terra", roof_mat="roof_slate")
                self.assertEqual(rb["record"]["floors"], 3)
                self.assertGreaterEqual(rb["parts_built"], 2)

                # P2.3: local cropped region render
                out_reg = Path(td) / "crop.png"
                rr = sc.render_region(out_reg, size=(320, 180), region=(40, 20, 120, 80), spp=4)
                self.assertEqual(rr["region"], [40, 20, 120, 80])
                with Image.open(out_reg) as im_crop:
                    self.assertEqual(im_crop.size, (120, 80))

                # P2.4: diagnostic layers
                dr = sc.render_diagnostics(Path(td) / "diag", layers=("beauty", "albedo", "normal", "depth", "primitive", "variance"), size=(160, 90), spp=4)
                for lyr in ("beauty", "albedo", "normal", "depth", "primitive", "variance"):
                    self.assertTrue(Path(dr["files"][lyr]).is_file())

                # P2.6: render-verified autofix
                af = sc.autofix(max_iterations=2, verify_render=True, render_size=(160, 90), render_spp=4)
                self.assertTrue(af["render_verified"])


if __name__ == "__main__":
    unittest.main()
