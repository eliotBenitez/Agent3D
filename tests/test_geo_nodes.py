"""Unit and transactional roundtrip tests for pure-Python Geometry Nodes."""

import json
from pathlib import Path
import tempfile
import unittest

from agent3d.geo_nodes import (
    FIELD_TYPES,
    GEO_NODE_TYPES,
    eval_field,
    evaluate_geo_node_graph,
    validate_geo_nodes,
)
from agent3d.sdk import Scene
from agent3d.solid import make_resolvers

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class GeoNodesEngineTests(unittest.TestCase):
    def setUp(self):
        self.num, self.vec = make_resolvers({"amp": 0.2, "cnt": 6})

    def test_all_primitives_build(self):
        primitives = {
            "box": {"type": "box", "size": [1, 2, 0.5], "segments": [2, 2, 1]},
            "grid": {"type": "grid", "size": [2, 2], "subdivisions": [4, 4]},
            "uv_sphere": {"type": "uv_sphere", "radius": 0.5, "segments": 12, "rings": 6},
            "icosphere": {"type": "icosphere", "radius": 0.5, "subdivisions": 1},
            "cylinder": {"type": "cylinder", "radius_bottom": 0.4, "radius_top": 0.2, "height": 1.0, "segments": 12},
            "cone": {"type": "cone", "radius": 0.4, "height": 0.8, "segments": 12},
            "torus": {"type": "torus", "major_radius": 0.5, "minor_radius": 0.15, "major_segments": 12, "minor_segments": 8},
        }
        for name, node in primitives.items():
            spec = {"nodes": {"p": node}, "output": "p"}
            verts, faces, uvs, stats = evaluate_geo_node_graph(spec, self.num, self.vec)
            self.assertGreater(len(verts), 0, name)
            self.assertGreater(len(faces), 0, name)
            self.assertEqual(len(uvs), len(verts), name)
            self.assertEqual(stats["triangles"], len(faces))

    def test_curves_and_sweep(self):
        spec = {
            "nodes": {
                "line": {"type": "curve_line", "start": [0, 0, 0], "end": [0, 0, 1], "samples": 6},
                "circ": {"type": "curve_circle", "radius": 0.1, "samples": 8},
                "bezier": {
                    "type": "curve_bezier",
                    "points": [[-1, 0, 0], [-0.5, 0, 1], [0.5, 0, 1], [1, 0, 0]],
                    "samples": 16,
                },
                "pipe_a": {"type": "curve_to_mesh", "curve": "line", "profile": "circ", "caps": True},
                "pipe_b": {"type": "curve_to_mesh", "curve": "bezier", "radius": 0.05, "segments": 8, "caps": True},
                "joined": {"type": "join_geometry", "geometries": ["pipe_a", "pipe_b"]},
            },
            "output": "joined",
        }
        verts, faces, _uvs, stats = evaluate_geo_node_graph(spec, self.num, self.vec)
        self.assertGreater(len(verts), 50)
        self.assertGreater(len(faces), 50)
        self.assertEqual(stats["nodes"], 6)

    def test_modifiers_fields_and_instancing(self):
        spec = {
            "nodes": {
                "g": {"type": "grid", "size": [2, 2], "subdivisions": [8, 8]},
                "d": {
                    "type": "set_position",
                    "geometry": "g",
                    "offset": {
                        "field": "math",
                        "op": "add",
                        "a": {"field": "noise", "scale": 1.0, "amplitude": "$amp", "seed": 3},
                        "b": {"field": "wave", "scale": 2.0, "amplitude": 0.05},
                    },
                    "selection": {"field": "gradient", "axis": "radial", "min": 0.0, "max": 1.0, "from_value": 1.0, "to_value": 0.2},
                    "selection_min": 0.3,
                },
                "sub": {"type": "subdivide", "geometry": "d", "level": 1},
                "slab": {"type": "solidify", "geometry": "sub", "thickness": 0.1},
                "pts": {"type": "distribute_points", "geometry": "g", "count": "$cnt", "seed": 5, "min_distance": 0.25},
                "mpts": {"type": "mesh_to_points", "geometry": "slab", "mode": "faces"},
                "inst_geo": {"type": "box", "size": [0.1, 0.1, 0.2]},
                "arr": {"type": "array", "geometry": "inst_geo", "count": 2, "offset": [0.15, 0, 0]},
                "scatt": {
                    "type": "instance_on_points",
                    "points": "pts",
                    "instance": "arr",
                    "align_normal": True,
                    "scale": {"field": "random", "seed": 2, "min": 0.8, "max": 1.2},
                },
                "out": {"type": "join_geometry", "geometries": ["slab", "scatt"]},
            },
            "output": "out",
        }
        verts, faces, _uvs, _stats = evaluate_geo_node_graph(spec, self.num, self.vec)
        self.assertGreater(len(verts), 200)
        self.assertGreater(len(faces), 200)
        # Ensure mpts (not connected to output) doesn't break validation
        doc = {"mode": "solid", "params": {"amp": 0.2, "cnt": 6}, "objects": {}, "geo_nodes": {"scene_g": spec}}
        self.assertEqual(validate_geo_nodes(doc, self.num, self.vec), ["scene_g"])

    def test_all_field_types_evaluate_deterministically(self):
        fields = [
            {"field": "noise", "scale": 1.5, "octaves": 3, "seed": 9},
            {"field": "voronoi", "scale": 2.0, "seed": 4, "invert": True},
            {"field": "wave", "scale": 3.0, "radial": True},
            {"field": "gradient", "axis": "x", "min": -1, "max": 1, "from_value": 0, "to_value": 10},
            {"field": "random", "seed": 7, "min": 1, "max": 2},
            {"field": "math", "op": "smoothstep", "a": 0.5, "min": 0.0, "max": 1.0},
        ]
        for f in fields:
            v1 = eval_field(f, (0.3, -0.2, 0.1), (0, 0, 1), 5, self.num, self.vec)
            v2 = eval_field(f, (0.3, -0.2, 0.1), (0, 0, 1), 5, self.num, self.vec)
            self.assertEqual(v1, v2, f)

    def test_validation_rejects_cycles_socket_mismatch_and_collisions(self):
        cycle_doc = {
            "mode": "solid",
            "objects": {},
            "geo_nodes": {
                "bad": {
                    "nodes": {
                        "a": {"type": "transform", "geometry": "b"},
                        "b": {"type": "transform", "geometry": "a"},
                    },
                    "output": "a",
                }
            },
        }
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            validate_geo_nodes(cycle_doc, self.num, self.vec)

        sock_doc = {
            "mode": "solid",
            "objects": {},
            "geo_nodes": {
                "bad": {
                    "nodes": {
                        "g": {"type": "grid"},
                        "p": {"type": "distribute_points", "geometry": "g", "count": 4},
                        "t": {"type": "transform", "geometry": "p"},
                    },
                    "output": "t",
                }
            },
        }
        with self.assertRaisesRegex(ValueError, "Socket mismatch"):
            validate_geo_nodes(sock_doc, self.num, self.vec)

        dup_doc = {
            "mode": "solid",
            "objects": {"hero": {"shape": ["box", 1, 1, 1]}},
            "geo_nodes": {"hero": {"nodes": {"b": {"type": "box"}}, "output": "b"}},
        }
        with self.assertRaisesRegex(ValueError, "Duplicate id"):
            validate_geo_nodes(dup_doc, self.num, self.vec)

        miss_doc = {
            "mode": "solid",
            "objects": {},
            "geo_nodes": {"bad": {"nodes": {"t": {"type": "transform", "geometry": "nope"}}, "output": "t"}},
        }
        with self.assertRaisesRegex(ValueError, "Missing input"):
            validate_geo_nodes(miss_doc, self.num, self.vec)

    def test_bob_free_scene_roundtrip_and_catalog(self):
        garden = json.loads((EXAMPLES / "geo_nodes_garden.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            with Scene(td) as s:
                cat = s.catalog()
                self.assertEqual(cat["geo_node_types"], list(GEO_NODE_TYPES))
                self.assertEqual(cat["geo_field_types"], list(FIELD_TYPES))

                r1 = s.apply(garden)
                self.assertEqual(r1["revision"], 1)
                self.assertIn("terrain", r1["geometry"])
                self.assertIn("pillars", r1["geometry"])
                self.assertIn("arch", r1["geometry"])
                base_tris = r1["geometry"]["pillars"]["faces"]

                r2 = s.set_params(pillar_count=4)
                self.assertEqual(r2["revision"], 2)
                self.assertLess(r2["geometry"]["pillars"]["faces"], base_tris)

                r3 = s.geo_nodes(
                    "orb",
                    nodes={"s": {"type": "icosphere", "radius": 0.25, "subdivisions": 1}},
                    output="s",
                    at=[0.0, 0.0, 1.0],
                    material={"preset": "brass"},
                )
                self.assertEqual(r3["revision"], 3)
                self.assertIn("orb", r3["geometry"])

                r4 = s.geo_nodes("orb", delete=True)
                self.assertEqual(r4["revision"], 4)
                self.assertNotIn("orb", r4["geometry"])

                r5 = s.rollback()
                self.assertEqual(r5["revision"], 5)
                self.assertIn("orb", r5["geometry"])


if __name__ == "__main__":
    unittest.main()
