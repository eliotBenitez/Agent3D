"""Unit and Bob-free roundtrip tests for upgraded sculpting engine."""

import json
import math
from pathlib import Path
import tempfile
import unittest

from agent3d.geo_nodes import evaluate_geo_node_graph
from agent3d.glb_tools import _topology_stats
from agent3d.sculpt import (
    SCULPT_BRUSHES,
    _build_adj,
    _compute_normals,
    apply_brush,
    build_mask_weights,
    interpolate_strokes,
    local_subdivide,
)
from agent3d.sdk import Scene
from agent3d.solid import make_resolvers

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _make_ico(subdiv=2, radius=0.5):
    num, vec = make_resolvers({})
    v, f, u, _ = evaluate_geo_node_graph(
        {"nodes": {"s": {"type": "icosphere", "radius": radius, "subdivisions": subdiv}}, "output": "s"},
        num,
        vec,
    )
    return v, f, u


def _max_disp(a, b):
    return max(math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2) for p, q in zip(a, b))


class SculptTests(unittest.TestCase):
    def test_all_ten_brushes_modify_mesh(self):
        self.assertEqual(len(SCULPT_BRUSHES), 10)
        base_v, faces, _ = _make_ico(subdiv=2)
        normals = _compute_normals(base_v, faces)
        adj = _build_adj(len(base_v), faces)
        for brush in SCULPT_BRUSHES:
            coords = list(base_v)
            apply_brush(
                coords,
                normals,
                adj,
                center=(0.0, -0.45, 0.15),
                radius=0.35,
                brush=brush,
                strength=0.6,
                delta=(0.0, -0.1, 0.1) if brush in ("grab", "snake_hook") else None,
            )
            disp = _max_disp(base_v, coords)
            self.assertGreater(disp, 1e-4, f"Brush {brush} did not move mesh")

    def test_symmetry_mirrors_strokes_exactly(self):
        base_v, faces, _ = _make_ico(subdiv=2)
        from agent3d.sculpt import expand_symmetry

        stamps = expand_symmetry([(0.25, -0.4, 0.1)], (0.05, -0.1, 0.0), ["x"])
        self.assertEqual(len(stamps), 2)
        self.assertAlmostEqual(stamps[0][0][0], -stamps[1][0][0], places=6)
        self.assertAlmostEqual(stamps[0][1][0], -stamps[1][1][0], places=6)

        # Applying symmetric draw stamps moves both +X and -X sides equally
        coords = list(base_v)
        normals = _compute_normals(coords, faces)
        adj = _build_adj(len(coords), faces)
        for pt, dlt in stamps:
            apply_brush(coords, normals, adj, pt, 0.25, "draw", 0.5, delta=dlt)
        pos_x_max = max(
            math.sqrt(sum((coords[i][k] - base_v[i][k]) ** 2 for k in range(3)))
            for i in range(len(coords))
            if base_v[i][0] > 0.05
        )
        neg_x_max = max(
            math.sqrt(sum((coords[i][k] - base_v[i][k]) ** 2 for k in range(3)))
            for i in range(len(coords))
            if base_v[i][0] < -0.05
        )
        self.assertGreater(pos_x_max, 1e-3)
        self.assertAlmostEqual(pos_x_max, neg_x_max, places=5)

    def test_mask_protects_vertices(self):
        base_v, faces, _ = _make_ico(subdiv=2)
        normals = _compute_normals(base_v, faces)
        adj = _build_adj(len(base_v), faces)

        # Axis mask protects bottom hemisphere (z <= 0)
        mw_axis = build_mask_weights(base_v, {"axis": "z", "max": 0.0})
        coords = list(base_v)
        apply_brush(coords, normals, adj, (0.0, -0.45, 0.0), 0.5, "inflate", 0.8, mask_weights=mw_axis)
        for i, v in enumerate(base_v):
            if v[2] <= 0.0:
                self.assertEqual(coords[i], v)

        # Region mask + invert
        mw_inv = build_mask_weights(base_v, {"at": [0.0, 0.0, 0.5], "radius": 0.25, "invert": True})
        self.assertIn(1.0, mw_inv)
        self.assertIn(0.0, mw_inv)

    def test_local_subdivide_preserves_watertight_manifold(self):
        base_v, faces, uvs = _make_ico(subdiv=1)
        new_v, new_f, _ = local_subdivide(base_v, faces, [(0.0, 0.0, 0.5)], radius=0.35, detail_size=0.15, uvs=uvs)
        self.assertGreater(len(new_f), len(faces))
        self.assertGreater(len(new_v), len(base_v))
        is_open, comps, _genus, vol, _area = _topology_stats(new_v, new_f)
        self.assertFalse(is_open, "local_subdivide must preserve closed manifold (zero T-junctions)")
        self.assertEqual(comps, 1)
        self.assertGreater(vol, 0.0)

    def test_stroke_interpolation_spacing(self):
        pts = interpolate_strokes([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], spacing_dist=0.2)
        self.assertEqual(len(pts), 6)
        self.assertAlmostEqual(pts[0][0], 0.0, places=6)
        self.assertAlmostEqual(pts[-1][0], 1.0, places=6)

    def test_bob_free_sculpted_bust_roundtrip(self):
        doc = json.loads((EXAMPLES / "sculpted_bust.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            with Scene(td) as s:
                r1 = s.apply(doc)
                self.assertEqual(r1["revision"], 1)
                self.assertIn("bust", r1["geometry"])
                self.assertFalse(r1["geometry"]["bust"]["open"])
                self.assertGreater(r1["geometry"]["bust"]["volume"], 0.0)
                base_tris = r1["geometry"]["bust"]["faces"]

                r2 = s.sculpt(
                    "bust",
                    brush="draw",
                    at=[0.0, -0.5, 0.25],
                    radius=0.2,
                    strength=0.4,
                    symmetry=["x"],
                )
                self.assertEqual(r2["revision"], 2)
                self.assertGreaterEqual(r2["geometry"]["bust"]["faces"], base_tris)

                ver = s.verify()
                self.assertEqual(ver["revision"], 2)


if __name__ == "__main__":
    unittest.main()
