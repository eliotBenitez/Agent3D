"""Comprehensive unit and MCP integration tests for Agent3D v2.3:
- Section 3 (03.01 - 03.25): Scene Data Model, ID Data Blocks, Collections,
  Hierarchy, Coordinate Spaces, Origin/Pivot, Apply Transforms, Custom Props,
  External Libraries, Multi-Scene.
- Section 4 (04.01 - 04.11): Dependency Graph, dirty flags, incremental eval,
  per-modifier cache, lazy geometry, parallel branches, time eval, explanations, cycles.
- Section 33 (33.01 - 33.04): Editable vs Evaluated separation with GLB publishing.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d.bmesh import BMesh
from agent3d.errors import Agent3DError
from agent3d.sdk import Scene


class TestV23SceneDataModelAndDepsgraph(unittest.TestCase):
    def test_all_datablocks_hierarchy_spaces_libraries_and_multiscene(self):
        # 03.01 - 03.25
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            with Scene(td_p / "proj_v23") as s:
                # Create all 15 DataBlock categories (03.01 - 03.15)
                car_mesh = s.meshes.new("car_body", bmesh=BMesh.create_cube((4.0, 2.0, 1.4)))
                wheel_mesh = s.meshes.new("wheel_mesh", bmesh=BMesh.create_cube((0.6, 0.3, 0.6)))
                paint = s.materials.new("car_paint", preset="copper", fields={"roughness": 0.15})
                tex = s.textures.new("noise_tex", kind="noise", params={"scale": 4.0})
                img = s.images.new("albedo_img", path="albedo.png", width=1024, height=1024)
                cam = s.cameras.new("main_cam", at=[6, -6, 3], look=[0, 0, 1], fov=40.0)
                sun = s.lights.new("sun_key", kind="sun", at=[10, 10, 20], power=500.0)
                road_curve = s.curves.new("road_path", splines=[{"type": "BEZIER", "points": [[0, 0, 0], [10, 0, 0]]}])
                arm = s.armatures.new("driver_rig", bones=[{"name": "root", "head": [0, 0, 0], "tail": [0, 0, 1]}])
                act = s.actions.new("drive_cycle", fcurves=[{"data_path": "location.x", "keys": [[0, 0], [48, 20]]}])
                ng = s.node_groups.new("scatter_trees", kind="geometry", inputs=[{"name": "density", "type": "float"}])
                sim = s.simulations.new("traffic_phys", kind="rigid_body", gravity=[0, 0, -9.81])
                s.world.sky = "clear_day"
                s.render_settings.spp = 64

                self.assertIn("noise_tex", s.textures)
                self.assertIn("albedo_img", s.images)
                self.assertIn("main_cam", s.cameras)
                self.assertIn("sun_key", s.lights)
                self.assertIn("road_path", s.curves)
                self.assertIn("driver_rig", s.armatures)
                self.assertIn("drive_cycle", s.actions)
                self.assertIn("scatter_trees", s.node_groups)
                self.assertIn("traffic_phys", s.simulations)
                self.assertEqual(s.world.sky, "clear_day")
                self.assertEqual(s.render_settings.spp, 64)

                # Checklist Section 3 example: car, wheels, linked duplicate, nested collections
                car = s.objects.new("car", data_name=car_mesh.name, material_name=paint.name, location=[0, 0, 0.7])
                car["license_plate"] = "A3D-203"  # 03.23 custom properties
                w_fl = s.objects.new("wheel_fl", data_name=wheel_mesh.name, parent_name="car", location=[1.2, -0.9, -0.4], role="wheel")
                w_fr = s.objects.new("wheel_fr", data_name=wheel_mesh.name, parent_name="car", location=[1.2, 0.9, -0.4], role="wheel")

                car.location.z += 0.1
                car.rotation.z = 45
                for wheel in car.children.filter(role="wheel"):
                    wheel.rotation.x += 90
                self.assertAlmostEqual(car.location.z, 0.8)
                self.assertAlmostEqual(w_fl.rotation.x, 90.0)
                self.assertEqual(len(car.children.filter(role="wheel")), 2)

                # 03.16 & 03.17: Shared Data Blocks + linked vs independent duplicate
                linked_copy = car.duplicate(linked=True, name="car_linked")
                linked_copy.location.x += 5.0
                self.assertIs(linked_copy.data, car.data)
                self.assertEqual(len(s.data_model.users_of(car_mesh)), 2)

                indep_copy = car.duplicate(linked=False, name="car_indep")
                self.assertIsNot(indep_copy.data, car.data)

                # 03.08 & 03.18: Nested collections
                traffic = s.collections.new("traffic")
                sedans = s.collections.new("sedans")
                traffic.add_child(sedans)
                sedans.add(car)
                traffic.add(linked_copy)
                self.assertEqual({o.name for o in traffic.all_objects()}, {"car", "car_linked"})

                # 03.20 & 03.21: Coordinate spaces (LOCAL, WORLD, PARENT, CUSTOM) + Origin & Pivot
                custom_m = np.eye(4)
                custom_m[:3, 3] = [10.0, 0.0, 0.0]
                w_world = w_fl.transform_point([0, 0, 0], from_space="LOCAL", to_space="WORLD")
                w_custom = w_fl.transform_point([0, 0, 0], from_space="LOCAL", to_space="CUSTOM", custom_matrix=custom_m)
                self.assertAlmostEqual(float(w_custom[0]), float(w_world[0]) - 10.0, places=5)

                # 03.22: Apply transform to geometry
                box_m = s.meshes.new("box_m", bmesh=BMesh.create_cube((1.0, 1.0, 1.0)))
                box_o = s.objects.new("box_o", data_name=box_m.name, location=[2.0, 0.0, 0.0], scale=[2.0, 1.0, 1.0])
                box_o.apply_transform()
                self.assertEqual(box_o.location, [0.0, 0.0, 0.0])
                self.assertEqual(box_o.scale, [1.0, 1.0, 1.0])
                xs = [v.co[0] for v in box_m.bmesh.verts]
                self.assertAlmostEqual(min(xs), 1.0, places=5)
                self.assertAlmostEqual(max(xs), 3.0, places=5)

                # 03.24: External managed libraries
                lib_file = td_p / "shared_lib.json"
                s.libraries.export_library(lib_file)

                # 03.25: Multiple scenes in one project
                s.save_data_model()
                s.create_scene("studio_shot", activate=True)
                linked_mat = s.libraries.link(lib_file, "material", "car_paint")
                self.assertEqual(linked_mat.library, str(lib_file.resolve()))
                s.save_data_model()
                self.assertEqual(sorted(s.list_scenes()), ["Scene", "studio_shot"])
                s.activate_scene("Scene")
                self.assertEqual(s.objects["car"]["license_plate"], "A3D-203")

    def test_depsgraph_incremental_cache_parallel_time_explain_cycles_and_arch33(self):
        # 04.01 - 04.11 & 33.01 - 33.04
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "dg_proj"
            with Scene(proj) as s:
                m_door = s.meshes.new("door_m", bmesh=BMesh.create_cube((1.0, 0.1, 2.0)))
                m_frame = s.meshes.new("frame_m", bmesh=BMesh.create_cube((1.2, 0.2, 2.2)))
                m_indep = s.meshes.new("indep_m", bmesh=BMesh.create_cube((0.5, 0.5, 0.5)))

                door = s.objects.new(
                    "door",
                    data_name=m_door.name,
                    location=[0, 0, 1.0],
                    modifiers=[{"key": "sc", "type": "scale", "factor": 1.0, "enabled": True}],
                )
                door["width"] = 1.0
                frame = s.objects.new("frame", data_name=m_frame.name, location=[0, 0, 1.1])
                indep = s.objects.new("indep", data_name=m_indep.name, location=[5, 0, 0.25])

                # 04.01: Property dependency door.width -> frame.scale.x
                s.depsgraph.link("door", "width", "frame", "scale.x", component="TRANSFORM", kind="property", fn=lambda w: float(w) + 0.2)
                # 04.09: Time-based animation dependency on indep.location.z
                s.depsgraph.link("clock", "time", "indep", "location.z", component="ANIMATION", kind="animation", fn=lambda t: 0.25 + 0.5 * t)

                # 04.11: Cycle detection rejects cyclic links
                with self.assertRaises(Agent3DError):
                    s.depsgraph.link("frame", "scale.x", "door", "width", component="TRANSFORM", kind="property")

                # Initial evaluation (parallel branches 04.07)
                ev0 = s.evaluate(time_sec=0.0, parallel=True)
                self.assertEqual(set(ev0["evaluated"]), {"door", "frame", "indep"})
                # Trigger lazy bounds & modifier cache miss (04.05, 04.06)
                b_before = door.evaluated().bounds
                self.assertEqual(s.depsgraph._cache_misses, 1)

                # Edit only door.width -> incremental eval must NOT recalculate indep! (04.03, 04.04)
                door["width"] = 1.5
                s.depsgraph.mark_dirty("door", "PARAMETERS", reason="door.width=1.5")
                ev1 = s.evaluate(time_sec=0.0)
                self.assertIn("door", ev1["evaluated"])
                self.assertIn("frame", ev1["evaluated"])
                self.assertNotIn("indep", ev1["evaluated"])
                self.assertAlmostEqual(frame.scale.x, 1.7, places=5)

                # Re-evaluating door geometry hits modifier cache because modifier & mesh didn't change (04.05)
                _ = door.evaluated().bounds
                self.assertGreaterEqual(s.depsgraph._cache_hits, 1)

                # 04.10: Explanation of recalculation
                reasons = s.explain_recalc(frame)
                self.assertTrue(any("propagated from door" in r for r in reasons))

                # 04.09: Arbitrary time evaluation
                ev_t2 = s.evaluate(time_sec=2.0)
                self.assertIn("indep", ev_t2["evaluated"])
                self.assertAlmostEqual(indep.location.z, 1.25, places=5)

                # 33.01 - 33.04: Publish evaluated GLB while preserving editable source Data Model
                pub = s.publish_data_model()
                self.assertEqual(pub["revision"], 1)

            # Re-open project in a fresh Scene instance and verify zero loss of editable data (33.04)
            with Scene(proj) as s2:
                self.assertEqual(s2.revision, 1)
                self.assertIn("door", s2.objects)
                self.assertEqual(s2.objects["door"]["width"], 1.5)
                self.assertTrue(all(f.is_quad for f in s2.meshes["door_m"].bmesh.faces))
                self.assertEqual(len(s2.dependencies("frame")["upstream"]), 1)

    def test_mcp_codemode_scene_data_model_and_publish(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "mcp_v23"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    code = """
from_cube = scene.meshes.new("cube_m")
# Use scene.objects & collections via Code Mode
m = scene.materials.new("gold_m", preset="gold")
o = scene.objects.new("hero", data_name="cube_m", material_name="gold_m", location=[0, 0, 1])
o.location.z += 0.5
scene.collections.new("heroes").add(o)
ev = scene.evaluate()
scene.save_data_model()
result = {"z": o.location.z, "evaluated": ev["evaluated"], "scenes": scene.list_scenes()}
"""
                    res = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(res.is_error, res.content)
                    out = json.loads(res.content[0].text)
                    self.assertAlmostEqual(out["result"]["z"], 1.5)
                    self.assertIn("hero", out["result"]["evaluated"])

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
