"""Comprehensive unit and MCP integration tests for Agent3D v2.5:
Section 8 (08.01 - 08.43): Geometry Nodes 2.0 — attributes & domains,
vectorized field math, mesh & curve ops, nested & million-scale instancing,
reusable Node Groups, Repeat/Simulation Zones, For Each Element, Switch,
per-node caching, intermediate inspection, and lifted graph limits.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d.bmesh import BMesh
from agent3d.geo_nodes_v2 import (
    DOMAINS,
    GN2_LIMITS,
    CurveGeo,
    GeoNodeGraph,
    GeometrySet,
    InstanceSet,
    PointsGeo,
    boolean_field,
    geometry_proximity,
    matrix_op,
    raycast_geometry,
    rotation_op,
    sample_index,
    sample_nearest,
    vector_math,
)
from agent3d.sdk import Scene


class TestV25GeoNodesV2AttributesAndFields(unittest.TestCase):
    def test_attributes_domains_and_interpolation(self):
        # 08.01 - 08.07
        self.assertEqual(DOMAINS, ("point", "edge", "face", "corner", "instance"))
        cube = BMesh.create_cube((2.0, 2.0, 2.0))
        geo = GeometrySet(mesh=cube)

        # Built-in fields (08.07)
        self.assertEqual(len(geo.get_attribute("index", "point")), 8)
        self.assertEqual(len(geo.get_attribute("id", "face")), 6)
        self.assertEqual(geo.get_attribute("position", "point").shape, (8, 3))
        self.assertEqual(geo.get_attribute("normal", "face").shape, (6, 3))
        self.assertEqual(geo.get_attribute("tangent", "edge").shape, (12, 3))

        # Store named attribute & domain interpolation across point/edge/face/corner
        heights = geo.get_attribute("position", "point")[:, 2]
        geo.set_attribute("height", "point", heights)
        self.assertEqual(geo.get_attribute("height", "face").shape, (6,))
        self.assertEqual(geo.get_attribute("height", "edge").shape, (12,))
        self.assertEqual(geo.get_attribute("height", "corner").shape, (24,))

        # Capture/Store/Transfer via graph nodes (08.01 - 08.04)
        g = GeoNodeGraph("attrs")
        g.add_node("src", "mesh_cube", size=[2, 2, 2])
        g.add_node("store", "store_named_attribute", geometry="@src", name="heat", domain="point", value=np.arange(8, dtype=np.float64))
        g.add_node("cap", "capture_attribute", geometry="@store", name="cap_val", domain="point", value=np.full(8, 3.0))
        g.add_node("dst", "points_grid", nx=4, ny=4, spacing=0.5)
        g.add_node("xfer", "attribute_transfer", source="@cap", target="@dst", name="heat", domain="point")
        out = g.evaluate("xfer")
        self.assertEqual(out.get_attribute("heat", "point").shape, (16,))

    def test_vectorized_fields_math_proximity_and_raycast(self):
        # 08.08 - 08.15, 08.41
        a = np.array([True, False, True])
        b = np.array([True, True, False])
        self.assertEqual(boolean_field("and", a, b).tolist(), [True, False, False])
        self.assertEqual(boolean_field("or", a, b).tolist(), [True, True, True])
        self.assertEqual(boolean_field("xor", a, b).tolist(), [False, True, True])
        self.assertEqual(boolean_field("not", a).tolist(), [False, True, False])
        self.assertTrue(boolean_field("gt", 5.0, 2.0))

        # Vector math (08.09)
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        self.assertTrue(np.allclose(vector_math("cross", v1, v2), [0, 0, 1]))
        self.assertAlmostEqual(float(vector_math("dot", v1, v2)), 0.0)
        self.assertAlmostEqual(float(vector_math("length", np.array([3.0, 4.0, 0.0]))), 5.0)
        self.assertTrue(np.allclose(vector_math("lerp", v1, v2, factor=0.5), [0.5, 0.5, 0.0]))

        # Matrix ops (08.10)
        m = matrix_op("compose", [1.0, 2.0, 3.0], rotation_deg=[0, 0, 90], scale=[2, 2, 2])
        pt_t = matrix_op("transform_point", m, [1.0, 0.0, 0.0])
        self.assertTrue(np.allclose(pt_t, [1.0, 4.0, 3.0], atol=1e-5))
        minv = matrix_op("invert", m)
        self.assertTrue(np.allclose(matrix_op("multiply", m, minv), np.eye(4), atol=1e-6))

        # Rotation & quaternion ops (08.11)
        q90 = rotation_op("from_euler", [0, 0, 90])
        rv = rotation_op("rotate_vector", q90, [1.0, 0.0, 0.0])
        self.assertTrue(np.allclose(rv, [0.0, 1.0, 0.0], atol=1e-5))
        q_align = rotation_op("align_to_vector", [0, 0, 1], [1, 0, 0])
        self.assertTrue(np.allclose(rotation_op("rotate_vector", q_align, [0, 0, 1]), [1, 0, 0], atol=1e-5))
        q_mid = rotation_op("slerp", rotation_op("from_euler", [0, 0, 0]), q90, factor=0.5)
        self.assertTrue(np.allclose(rotation_op("to_euler", q_mid), [0, 0, 45], atol=1e-3))

        # Sample Index, Sample Nearest, Geometry Proximity, Raycast (08.12 - 08.15)
        geo = GeometrySet(mesh=BMesh.create_cube((2.0, 2.0, 2.0)))
        idx_vals = sample_index(geo, "position", [0, 1], domain="point")
        self.assertEqual(idx_vals.shape, (2, 3))
        sn = sample_nearest(geo, [[10.0, 0.0, 0.0]], attribute="position", domain="point")
        self.assertEqual(sn["index"].shape, (1,))
        prox = geometry_proximity(geo, [[0.0, 0.0, 5.0]], domain="point")
        self.assertGreater(float(prox["distance"][0]), 3.0)
        rc = raycast_geometry(geo, [[0.0, -5.0, 0.0], [10.0, 10.0, 10.0]], [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertEqual(rc["hit"].tolist(), [True, False])
        self.assertAlmostEqual(float(rc["distance"][0]), 4.0, places=4)


class TestV25GeoNodesV2GeometryAndGraphs(unittest.TestCase):
    def test_mesh_and_curve_nodes(self):
        # 08.16 - 08.30
        g = GeoNodeGraph("geom_ops")
        g.add_node("c1", "mesh_cube", size=[2.0, 2.0, 2.0])
        g.add_node("c2", "mesh_cube", size=[1.5, 1.5, 1.5], center=[0.8, 0.0, 0.0])
        g.add_node("ext", "extrude_mesh", geometry="@c1", offset=0.2)
        g.add_node("bool_u", "mesh_boolean", a="@c1", b="@c2", op="union")
        g.add_node("bool_d", "mesh_boolean", a="@c1", b="@c2", op="difference")
        g.add_node("bool_i", "mesh_boolean", a="@c1", b="@c2", op="intersect")
        g.add_node("del", "delete_geometry", geometry="@c1", selection=[True, False, False, False, False, False], domain="face")
        g.add_node("sep", "separate_geometry", geometry="@c1", selection=[True, True, False, False, False, False])
        g.add_node("mrg", "merge_by_distance", geometry="@c1", distance=1e-4)
        g.add_node("dual", "dual_mesh", geometry="@c1")
        g.add_node("tri", "triangulate", geometry="@c1")
        g.add_node("scl", "scale_elements", geometry="@c1", scale=0.5)
        g.add_node("hull", "convex_hull", geometry="@c1")
        g.add_node("bbox", "bounding_box", geometry="@ext")
        g.add_node("m2c", "mesh_to_curve", geometry="@c1")
        g.add_node("line", "curve_line", start=[0, 0, 0], end=[4, 0, 0], count=5)
        g.add_node("resamp", "resample_curve", geometry="@line", count=10)
        g.add_node("trim", "trim_curve", geometry="@line", start=0.25, end=0.75)
        g.add_node("c2p", "curve_to_points", geometry="@resamp")

        self.assertGreater(g.evaluate("ext").count("face"), 6)
        self.assertGreater(g.evaluate("bool_u").count("face"), 0)
        self.assertGreater(g.evaluate("bool_d").count("face"), 0)
        self.assertGreater(g.evaluate("bool_i").count("face"), 0)
        self.assertEqual(g.evaluate("del").count("face"), 5)
        self.assertEqual(g.evaluate("sep").count("face"), 2)
        self.assertEqual(g.evaluate("mrg").count("point"), 8)
        self.assertEqual(g.evaluate("dual").count("face"), 8)  # octahedron dual of cube!
        self.assertEqual(g.evaluate("tri").count("face"), 12)
        self.assertEqual(g.evaluate("scl").count("face"), 6)
        self.assertEqual(g.evaluate("hull").count("face"), 12)
        self.assertEqual(g.evaluate("bbox").count("face"), 6)
        self.assertEqual(len(g.evaluate("m2c").curve.points), 8)
        self.assertEqual(len(g.evaluate("resamp").curve.points), 10)
        self.assertAlmostEqual(float(g.evaluate("trim").curve.points[0, 0]), 1.0, places=4)
        self.assertAlmostEqual(float(g.evaluate("trim").curve.points[-1, 0]), 3.0, places=4)
        self.assertEqual(g.evaluate("c2p").count("point"), 10)

        # Fillet curve (08.28)
        cg = GeoNodeGraph("fillet")
        cg.nodes["l"] = {"type": "curve_circle", "radius": 1.0, "resolution": 4}
        cg.nodes["f"] = {"type": "fillet_curve", "geometry": "@l", "radius": 0.2, "segments": 3}
        self.assertGreater(len(cg.evaluate("f").curve.points), 4)

    def test_groups_zones_switch_cache_inspect_and_million_instances(self):
        # 08.31 - 08.43
        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "gn2_proj") as s:
                # 08.33 & 08.34: Reusable Node Group with interface
                s.create_node_group(
                    "scaled_box",
                    inputs=[{"name": "size", "type": "array", "default": [1, 1, 1]}],
                    outputs=[{"name": "geometry", "type": "geometry"}],
                    nodes={
                        "in_sz": {"type": "group_input", "name": "size", "default": [1, 1, 1]},
                        "box": {"type": "mesh_cube", "size": "@in_sz"},
                    },
                    output_node="box",
                )
                g = s.geo_graph("main")
                g.add_node("grp_box", "group", group="scaled_box", size=[0.5, 0.5, 0.5])
                g.add_node("alt_box", "mesh_cube", size=[2.0, 2.0, 2.0])
                g.add_node("sw", "switch", switch=True, true="@grp_box", false="@alt_box")
                g.add_node("isw", "index_switch", index=1, items=["@grp_box", "@alt_box"])
                g.add_node("rep", "repeat_zone", geometry="@grp_box", iterations=3, step_offset=[1.0, 0.0, 0.0])
                g.add_node("sim", "simulation_zone", geometry="@grp_box", velocity=[0.0, 0.0, 1.0])
                g.add_node("fee", "for_each_element", geometry="@grp_box", domain="face", fn=lambda f, i: setattr(f, "material_name", f"m_{i}"))

                self.assertAlmostEqual(float(g.evaluate("sw").positions("point")[:, 0].max()), 0.25, places=4)
                self.assertAlmostEqual(float(g.evaluate("isw").positions("point")[:, 0].max()), 1.0, places=4)
                self.assertAlmostEqual(float(g.evaluate("rep").positions("point")[:, 0].max()), 3.25, places=4)
                self.assertEqual(g.evaluate("fee").mesh.faces[2].material_name, "m_2")

                # 08.36: Simulation zone state accumulates across frames
                s0 = g.evaluate("sim", frame=0)
                s1 = g.evaluate("sim", frame=1)
                s2 = g.evaluate("sim", frame=2)
                self.assertAlmostEqual(float(s2.positions("point")[:, 2].max()) - float(s0.positions("point")[:, 2].max()), 2.0, places=4)

                # 08.39: Per-node cache hit on repeat evaluation
                hits_before = g.cache_hits
                g.evaluate("sw")
                self.assertGreater(g.cache_hits, hits_before)

                # 08.40: Intermediate inspection
                insp = g.inspect_node("sw")
                self.assertEqual(insp["faces"], 6)

                # 08.31 & 08.32: Nested instances & realize_instances
                g_nest = s.geo_graph("nested")
                g_nest.add_node("leaf", "mesh_cube", size=[0.2, 0.2, 0.2])
                g_nest.add_node("sub_pts", "points_grid", nx=2, ny=2, spacing=0.5)
                g_nest.add_node("cluster", "instance_on_points", points="@sub_pts", instance="@leaf")
                g_nest.add_node("root_pts", "points_grid", nx=3, ny=1, spacing=2.0)
                g_nest.add_node("forest", "instance_on_points", points="@root_pts", instance="@cluster")
                g_nest.add_node("real", "realize_instances", geometry="@forest")
                nested_res = g_nest.evaluate("forest")
                self.assertEqual(nested_res.instances.total_nested_count(), 12)
                realized = g_nest.evaluate("real")
                self.assertEqual(realized.count("face"), 72)  # 12 cubes * 6 faces

                # 08.42 & 08.43: 1,000,000 unmaterialized instances without blowing limits/memory
                t0 = time.perf_counter()
                g_big = s.geo_graph("million")
                g_big.add_node("pts", "points_grid", nx=1000, ny=1000, spacing=1.0)
                g_big.add_node("tree", "mesh_cube", size=[0.4, 0.4, 2.0])
                g_big.add_node("inst", "instance_on_points", points="@pts", instance="@tree")
                big = g_big.evaluate("inst")
                elapsed = time.perf_counter() - t0
                self.assertEqual(big.count("instance"), 1_000_000)
                self.assertLess(elapsed, 5.0)
                self.assertGreaterEqual(GN2_LIMITS["max_instances"], 1_000_000)

    def test_mcp_codemode_geo_nodes_v2(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "mcp_v25"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    code = """
g = scene.geo_graph("city_grid")
g.add_node("pts", "points_grid", nx=10, ny=10, spacing=5.0)
g.add_node("bldg", "mesh_cube", size=[3.0, 3.0, 8.0])
g.add_node("inst", "instance_on_points", points="@pts", instance="@bldg")
res = g.evaluate("inst")
caps = scene.capabilities()
result = {"instances": res.count("instance"), "max_instances": caps["backends"]["geo_nodes"]["limits"]["max_instances"]}
"""
                    r = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(r.is_error, r.content)
                    out = json.loads(r.content[0].text)
                    self.assertEqual(out["result"]["instances"], 100)
                    self.assertEqual(out["result"]["max_instances"], 10_000_000)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
