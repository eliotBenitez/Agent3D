"""Comprehensive unit and MCP integration tests for Agent3D v2.4:
- Section 5 (05.01 - 05.24): All 17 Object Constraints, influence & evaluation order,
  safe AST math Drivers (cross-object, time, distance, physics, material, modifier).
- Section 7 (07.01 - 07.41): All 32 extended modifiers + quad Catmull-Clark,
  filtered bevel, quad remesh, vertex-group masks, attribute preservation,
  independent baking, per-stage inspection, preview vs final quality.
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
from agent3d.constraints import (
    CONSTRAINT_TYPES,
    eval_driver_expression,
)
from agent3d.errors import Agent3DError
from agent3d.modifier_stack import (
    EXTENDED_MODIFIER_TYPES,
    apply_single_modifier,
    catmull_clark,
    evaluate_modifier_stack,
)
from agent3d.sdk import Scene


class TestV24ConstraintsAndDrivers(unittest.TestCase):
    def test_all_17_constraints_influence_and_order(self):
        # 05.01 - 05.18
        self.assertEqual(len(CONSTRAINT_TYPES), 17)
        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "cons_proj") as s:
                tgt_mesh = s.meshes.new("tgt_m", bmesh=BMesh.create_cube((1.0, 1.0, 1.0)))
                tgt = s.objects.new("target", data_name=tgt_mesh.name, location=[2.0, 4.0, 6.0], rotation=[10, 20, 30], scale=[2, 2, 2])
                path = s.curves.new("path", splines=[{"type": "POLY", "points": [[0, 0, 0], [10, 0, 0]]}])

                # 05.01 Copy Location + influence 0.5
                a = s.objects.new("a", location=[0, 0, 0])
                a.add_constraint("cl", "copy_location", target="target", influence=0.5)
                s.evaluate()
                self.assertAlmostEqual(a.location.x, 1.0, places=4)
                self.assertAlmostEqual(a.location.z, 3.0, places=4)

                # 05.02 Copy Rotation
                b = s.objects.new("b", rotation=[0, 0, 0])
                b.add_constraint("cr", "copy_rotation", target="target")
                s.evaluate()
                self.assertAlmostEqual(b.rotation.y, 20.0, places=4)

                # 05.03 Copy Scale
                c = s.objects.new("c", scale=[1, 1, 1])
                c.add_constraint("cs", "copy_scale", target="target")
                s.evaluate()
                self.assertAlmostEqual(c.scale.x, 2.0, places=4)

                # 05.04 Copy Transforms
                d = s.objects.new("d")
                d.add_constraint("ct", "copy_transforms", target="target")
                s.evaluate()
                self.assertAlmostEqual(d.location.y, 4.0, places=4)
                self.assertAlmostEqual(d.scale.z, 2.0, places=4)

                # 05.05 Track To, 05.06 Damped Track, 05.07 Locked Track
                cam = s.objects.new("cam", location=[0, 0, 0])
                cam.track_to(tgt)
                s.evaluate()
                self.assertTrue(any(abs(v) > 1e-3 for v in cam.rotation.to_list()))

                dt_obj = s.objects.new("dt_obj", location=[0, 0, 0])
                dt_obj.add_constraint("dt", "damped_track", target="target")
                lt_obj = s.objects.new("lt_obj", location=[0, 0, 0])
                lt_obj.add_constraint("lt", "locked_track", target="target", lock_axis="Z")
                s.evaluate()
                self.assertEqual(lt_obj.rotation.x, 0.0)
                self.assertNotEqual(lt_obj.rotation.z, 0.0)

                # 05.08 Child Of
                co_obj = s.objects.new("co_obj", location=[1, 0, 0])
                co_obj.add_constraint("co", "child_of", target="target")
                s.evaluate()
                self.assertNotEqual(co_obj.location.x, 1.0)

                # 05.09 Follow Path & 05.10 Clamp To
                fp_obj = s.objects.new("fp_obj")
                fp_obj.add_constraint("fp", "follow_path", target="path", offset_factor=0.3, follow_curve=True)
                ct_obj = s.objects.new("ct_obj", location=[4.0, 5.0, 2.0])
                ct_obj.add_constraint("clp", "clamp_to", target="path")
                s.evaluate()
                self.assertAlmostEqual(fp_obj.location.x, 3.0, places=4)
                self.assertAlmostEqual(ct_obj.location.x, 4.0, places=4)
                self.assertAlmostEqual(ct_obj.location.y, 0.0, places=4)

                # 05.11 Limit Location, 05.12 Limit Rotation, 05.13 Limit Scale
                lim = s.objects.new("lim", location=[5, -5, 10], rotation=[90, 0, 0], scale=[5, 0.1, 1])
                lim.add_constraint("ll", "limit_location", max_x=2.0, min_y=-1.0, max_z=3.0)
                lim.add_constraint("lr", "limit_rotation", max_x=45.0)
                lim.add_constraint("ls", "limit_scale", max_x=2.0, min_y=0.5)
                s.evaluate()
                self.assertEqual(lim.location.to_list(), [2.0, -1.0, 3.0])
                self.assertEqual(lim.rotation.x, 45.0)
                self.assertEqual(lim.scale.x, 2.0)
                self.assertEqual(lim.scale.y, 0.5)

                # 05.14 Maintain Distance
                md_obj = s.objects.new("md_obj", location=[2.0, 4.0, 10.0])
                md_obj.add_constraint("md", "maintain_distance", target="target", distance=2.0, mode="on_surface")
                s.evaluate()
                dist_val = float(np.linalg.norm(md_obj.location.to_numpy() - tgt.location.to_numpy()))
                self.assertAlmostEqual(dist_val, 2.0, places=4)

                # 05.15 Floor
                fl_obj = s.objects.new("fl_obj", location=[0, 0, -2.5])
                fl_obj.add_constraint("fl", "floor", floor_z=0.0, offset=0.2)
                s.evaluate()
                self.assertAlmostEqual(fl_obj.location.z, 0.2, places=4)

                # 05.16 Shrinkwrap Constraint
                sw_obj = s.objects.new("sw_obj", location=[2.0, 4.0, 8.0])
                sw_obj.add_constraint("sw", "shrinkwrap", target="target", offset=0.0)
                s.evaluate()
                self.assertLess(sw_obj.location.z, 8.0)

                # 05.17 Transformation Constraint + 05.18 Order Reordering
                tr_obj = s.objects.new("tr_obj", location=[0, 0, 0])
                tr_obj.add_constraint("tr", "transformation", target="target", from_channel="location", from_axis="x", from_min=0.0, from_max=4.0, to_channel="location", to_axis="z", to_min=0.0, to_max=10.0)
                tr_obj.add_constraint("cap_z", "limit_location", max_z=3.0)
                s.evaluate()
                self.assertAlmostEqual(tr_obj.location.z, 3.0, places=4)  # limit ran after transformation

                # Reorder so transformation runs after limit_location
                order = tr_obj.move_constraint("cap_z", 0)
                self.assertEqual(order, ["cap_z", "tr"])
                s.evaluate()
                self.assertAlmostEqual(tr_obj.location.z, 5.0, places=4)

    def test_drivers_math_cross_object_time_distance_physics_material_modifier_and_security(self):
        # 05.19 - 05.24
        self.assertAlmostEqual(eval_driver_expression("clamp(sin(pi / 2) * 10, 0, 5)", {}), 5.0, places=5)
        with self.assertRaises(Agent3DError):
            eval_driver_expression("__import__('os').system('echo nope')", {})
        with self.assertRaises(Agent3DError):
            eval_driver_expression("open('/etc/passwd')", {})

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "drv_proj"
            with Scene(proj) as s:
                car = s.objects.new("car", location=[0, 0, 0])
                car["travel_distance"] = 3.0
                car["radius"] = 0.5
                wheel = s.objects.new(
                    "wheel",
                    location=[0, 0, 0],
                    modifiers=[{"key": "tw", "type": "simple_deform", "mode": "twist", "angle": 0.0}],
                )
                sensor = s.objects.new("sensor", location=[3.0, 4.0, 0.0])
                lamp = s.lights.new("lamp", power=100.0)
                mat = s.materials.new("mat", preset="gold", fields={"roughness": 0.2})

                # 05.19 & 05.20 cross-object property driver: wheel.rotation.x = distance / radius
                s.add_driver(
                    "object", "wheel", "rotation.x", "distance / radius",
                    variables={
                        "distance": {"kind": "property", "object": "car", "path": "travel_distance"},
                        "radius": {"kind": "property", "object": "car", "path": "radius"},
                    },
                )
                # 05.21 time driver on light energy
                s.add_driver("light", "lamp", "energy", "max(0, 1 - t * 0.25) * 500")
                # 05.22 distance driver on material roughness
                s.add_driver(
                    "material", "mat", "roughness", "clamp(d / 10.0, 0.0, 1.0)",
                    variables={"d": {"kind": "distance", "a": "car", "b": "sensor"}},
                )
                # 05.23 & 05.24 physics state driver on modifier parameter
                s.add_driver(
                    "modifier", "wheel", "tw.angle", "speed * 15.0",
                    variables={"speed": {"kind": "physics", "key": "speed"}},
                )

                s.evaluate(time_sec=2.0, physics_state={"speed": 4.0})
                self.assertAlmostEqual(wheel.rotation.x, 6.0, places=4)
                self.assertAlmostEqual(lamp.energy, 250.0, places=4)
                self.assertAlmostEqual(mat.fields["roughness"], 0.5, places=4)
                self.assertAlmostEqual(wheel.modifiers[0]["angle"], 60.0, places=4)

                # Save & reload preserves constraints & drivers
                s.save_data_model()

            with Scene(proj) as s2:
                self.assertEqual(len(s2.drivers), 4)
                self.assertEqual(s2.physics_state.get("speed"), 4.0)


class TestV24ExtendedModifiers(unittest.TestCase):
    def test_all_32_extended_modifiers_and_topology_validity(self):
        # 07.01 - 07.32
        base = BMesh.create_cube((1.0, 1.0, 1.0))
        base.vertex_groups.set_weight("mask_g", base.verts[0], 1.0)
        base.vertex_groups.set_weight("mask_g", base.verts[1], 1.0)
        base.vertex_groups.set_weight("mask_g", base.verts[2], 1.0)
        base.vertex_groups.set_weight("mask_g", base.verts[3], 1.0)
        base.vertex_groups.set_weight("b_g", base.verts[0], 0.5)
        base.edges[0].crease = 0.8

        mod_specs = [
            {"type": "screw", "steps": 6, "screw_offset": 0.3},
            {"type": "skin", "radius": 0.04},
            {"type": "wireframe", "thickness": 0.1},
            {"type": "weld", "distance": 0.01},
            {"type": "build", "ratio": 0.5},
            {"type": "mask", "vertex_group": "mask_g", "threshold": 0.5},
            {"type": "edge_split", "angle_deg": 45.0},
            {"type": "armature", "bones": {"mask_g": [0.0, 0.0, 0.2]}},
            {"type": "curve", "points": [[0, 0, 0], [1, 0.5, 0], [2, 0, 0]]},
            {"type": "cast", "shape": "sphere", "factor": 0.5, "radius": 0.8},
            {"type": "hook", "center": [0, 0, 0.5], "delta": [0, 0, 0.3], "radius": 1.2},
            {"type": "mesh_deform", "cage_delta": [0.1, 0.0, 0.2]},
            {"type": "laplacian_deform", "anchor_targets": {str(base.verts[0].uid): [0, 0, 0.8]}, "iterations": 2},
            {"type": "laplacian_smooth", "iterations": 2, "lambda_factor": 0.3},
            {"type": "corrective_smooth", "iterations": 2},
            {"type": "simple_deform", "mode": "twist", "angle": 90.0},
            {"type": "simple_deform", "mode": "bend", "angle": 45.0},
            {"type": "simple_deform", "mode": "taper", "factor": 0.4},
            {"type": "simple_deform", "mode": "stretch", "factor": 0.3},
            {"type": "warp", "from_pos": [0, 0, 0], "to_pos": [0, 0, 0.4], "radius": 1.5},
            {"type": "wave", "height": 0.1, "width": 1.0},
            {"type": "normal_edit", "mode": "radial", "target": [0, 0, 0]},
            {"type": "data_transfer", "source_bmesh": base},
            {"type": "uv_project", "scale": 2.0},
            {"type": "uv_warp", "offset": [0.1, 0.2], "scale": [1.5, 1.5]},
            {"type": "mesh_to_volume", "voxel_size": 0.3},
            {"type": "volume_to_mesh", "threshold": 0.2, "voxel_size": 0.3},
            {"type": "volume_displace", "strength": 0.1},
            {"type": "multires", "preview_levels": 1, "render_levels": 2},
            {"type": "adaptive_subdivision", "max_area": 0.5},
            {"type": "geometry_nodes", "scale": 1.2, "offset": [0, 0, 0.1]},
            {"type": "vertex_weight_edit", "vertex_group": "mask_g", "add": 0.1},
            {"type": "vertex_weight_mix", "group_a": "mask_g", "group_b": "b_g", "mix_mode": "add"},
            {"type": "vertex_weight_proximity", "vertex_group": "prox", "target_pos": [0, 0, 0], "max_distance": 2.0},
            {"type": "simulation", "gravity": [0, 0, -9.81], "dt": 0.05, "steps": 2, "floor_z": -1.0},
        ]
        for spec in mod_specs:
            copy_bm = BMesh.from_dict(base.to_dict())
            out = apply_single_modifier(copy_bm, spec, quality="preview")
            topo = out.validate_topology()
            self.assertEqual(topo["nan_verts"], 0, f"NaN in modifier {spec['type']}")
            self.assertGreater(topo["faces"], 0, f"No faces after modifier {spec['type']}")

        # Verify volume chain: mesh_to_volume -> volume_displace -> volume_to_mesh
        vbm = BMesh.from_dict(base.to_dict())
        vbm = apply_single_modifier(vbm, {"type": "mesh_to_volume", "voxel_size": 0.3})
        vbm = apply_single_modifier(vbm, {"type": "volume_displace", "strength": 0.05})
        vbm = apply_single_modifier(vbm, {"type": "volume_to_mesh", "threshold": 0.1})
        self.assertTrue(vbm.validate_topology()["ok"])

    def test_catmull_clark_attributes_bevel_remesh_mask_bake_inspect_quality(self):
        # 07.33 - 07.41
        bm = BMesh.create_cube((2.0, 2.0, 2.0))
        bm.attributes.create("wear", domain="face", data_type="float", default=0.0)
        bm.attributes.set("wear", bm.faces[0], 0.9, domain="face")
        bm.attributes.create("heat", domain="point", data_type="float", default=0.0)
        bm.attributes.set("heat", bm.verts[0], 0.75, domain="point")
        bm.vertex_groups.set_weight("top_half", bm.verts[4], 1.0)
        bm.edges[0].crease = 1.0

        # 07.33 & 07.38: Pure quad Catmull-Clark preserves attributes & vertex groups
        sub = catmull_clark(bm, levels=1)
        topo = sub.validate_topology()
        self.assertTrue(topo["ok"])
        self.assertEqual(topo["quads"], 24)
        self.assertEqual(topo["triangles"], 0)
        self.assertEqual(topo["ngons"], 0)
        self.assertTrue(any(abs(sub.attributes.get("wear", f, domain="face") - 0.9) < 1e-6 for f in sub.faces))
        self.assertTrue(any(abs(sub.attributes.get("heat", v, domain="point") - 0.75) < 1e-6 for v in sub.verts))
        self.assertTrue(any(sub.vertex_groups.get_weight("top_half", v) > 0.0 for v in sub.verts))

        # 07.34 & 07.35: Filtered bevel (angle, weight/crease, group)
        b_out = apply_single_modifier(BMesh.from_dict(bm.to_dict()), {"type": "bevel", "width": 0.05, "segments": 2, "angle_limit_deg": 80.0, "use_weight": True})
        self.assertGreater(len(b_out.faces), 6)

        # 07.36: Quad remesh
        rq = apply_single_modifier(BMesh.from_dict(bm.to_dict()), {"type": "quad_remesh", "target_size": 0.8})
        self.assertEqual(rq.validate_topology()["quads"], len(rq.faces))

        # 07.39, 07.40, 07.41: Stage inspection, preview vs final, independent bake
        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "mod_proj") as s:
                md = s.meshes.new("m1", bmesh=BMesh.create_cube((1.0, 1.0, 1.0)))
                obj = s.objects.new(
                    "obj",
                    data_name=md.name,
                    modifiers=[
                        {"key": "sub", "type": "subdivision", "preview_levels": 1, "render_levels": 2, "enabled": True},
                        {"key": "tw", "type": "simple_deform", "mode": "twist", "angle": 45.0, "enabled": True},
                    ],
                )
                prev = obj.inspect_modifier_stage("sub", quality="preview")
                fin = obj.inspect_modifier_stage("sub", quality="final")
                self.assertEqual(prev["stages"][0]["topology"]["faces"], 24)
                self.assertEqual(fin["stages"][0]["topology"]["faces"], 96)

                baked = obj.bake_modifier("sub")
                self.assertEqual(baked["baked"], "sub")
                self.assertEqual(baked["remaining_modifiers"], 1)
                self.assertEqual(len(md.bmesh.faces), 96)

    def test_mcp_codemode_v24_constraints_drivers_modifiers(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "mcp_v24"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    code = """
lamp = scene.lights.new("key", power=100.0)
cam = scene.objects.new("cam", location=[0, -5, 1])
hero = scene.objects.new("hero", location=[0, 0, 1])
cam.track_to(hero)
scene.add_driver("light", "key", "energy", "max(0, 1 - t * 0.5) * 400")
ev = scene.evaluate(time_sec=1.0)
scene.save_data_model()
result = {"lamp_energy": lamp.energy, "cam_rot": cam.rotation.to_list(), "evaluated": ev["evaluated"]}
"""
                    res = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(res.is_error, res.content)
                    out = json.loads(res.content[0].text)
                    self.assertAlmostEqual(out["result"]["lamp_energy"], 200.0, places=3)
                    self.assertIn("cam", out["result"]["evaluated"])

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
