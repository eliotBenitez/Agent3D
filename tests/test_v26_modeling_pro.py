"""Comprehensive unit and MCP integration tests for Agent3D v2.6:
- Section 9 (09.01 - 09.17): Bezier, B-Spline, NURBS curves & surfaces,
  Catmull-Rom, closed splines, radius/tilt/twist, bevel, sweep, loft, revolve,
  curve deform, intersect/trim, uniform arc-length, SVG import, 3D text.
- Section 10 (10.01 - 10.18): Corner UVs, multi-UV channels, seams, ABF/conformal/
  Smart UV, islands, pack, average scale, minimize stretch, pin/unpin, stitch/weld,
  texel density, UDIM, trimsheets, auto_fix, UV transfer, stretch analysis.
- Section 11 (11.01 - 11.20): Dyntopo, multires, face sets, auto-masking,
  9 new brushes, sculpt layers, curve detail, local adaptive & quad remesh,
  semantic region sculpting.
- Section 13 (13.01 - 13.17): High-to-low cage bake of all 9 maps, padding,
  PBR export, SDK painting, image projection, decals, procedural masks.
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

from agent3d.baking import TextureBaker, TexturePainter, generate_procedural_mask
from agent3d.bmesh import BMesh
from agent3d.curves import (
    BezierPoint,
    BezierSpline,
    BSpline,
    CatmullRomSpline,
    NURBSCurve,
    NURBSSurface,
    circle_curve,
    import_svg,
    intersect_curves,
    loft_curves,
    text_3d,
)
from agent3d.sculpt_v2 import SculptSession
from agent3d.sdk import Scene
from agent3d.uv_tools import UVManager, transfer_uv


class TestV26CurvesAndNURBS(unittest.TestCase):
    def test_all_curves_surfaces_svg_and_text3d(self):
        # 09.01 Bezier with handles, radius, tilt, closed (09.06 - 09.08)
        bz = BezierSpline(
            [
                BezierPoint.from_co([0, 0, 0], [-0.5, 0, 0], [0.5, 0.5, 0], radius=1.0, tilt=0.0),
                BezierPoint.from_co([2, 0, 0], [1.5, -0.5, 0], [2.5, 0, 0], radius=0.5, tilt=0.5),
                BezierPoint.from_co([4, 1, 0], [3.5, 1, 0], [4.5, 1, 0], radius=1.2, tilt=1.0),
            ],
            closed=False,
        )
        pts_u, rads_u, tilts_u = bz.sample_uniform(20)
        self.assertEqual(pts_u.shape, (20, 3))
        # Check approximately uniform spacing (09.15)
        segs = np.linalg.norm(pts_u[1:] - pts_u[:-1], axis=1)
        self.assertLess(float(segs.max() - segs.min()), 0.15)

        # 09.09 Bevel profile & 09.10 Sweep with twist
        pipe = bz.bevel_profile(radius=0.05, segments=8, steps=16, twist_deg=90.0)
        self.assertTrue(pipe.validate_topology()["ok"])
        self.assertGreater(len(pipe.faces), 50)

        # 09.02 B-Spline & 09.03 NURBS Curve
        bs = BSpline([[0, 0, 0], [1, 2, 0], [2, -1, 0], [3, 0, 0]], degree=3)
        self.assertEqual(bs.sample(16)[0].shape, (16, 3))
        nc = NURBSCurve([[0, 0, 0], [1, 1, 0], [2, 1, 0], [3, 0, 0]], weights=[1.0, 2.5, 2.5, 1.0], degree=3)
        self.assertEqual(nc.sample(16)[0].shape, (16, 3))

        # 09.04 NURBS Surface -> pure quad BMesh
        grid = [[[float(i), float(j), float(0.4 * np.sin(i) * np.cos(j))] for j in range(4)] for i in range(4)]
        ns = NURBSSurface(grid, degree_u=2, degree_v=2)
        ns_bm = ns.to_bmesh(res_u=8, res_v=8)
        self.assertTrue(ns_bm.validate_topology()["ok"])
        self.assertEqual(ns_bm.validate_topology()["quads"], len(ns_bm.faces))

        # 09.05 Catmull-Rom closed spline
        cr = CatmullRomSpline([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], closed=True)
        self.assertEqual(cr.sample(24)[0].shape, (24, 3))

        # 09.11 Loft & 09.12 Revolve & 09.13 Curve Deform
        c1 = circle_curve(0.5, segments=12, z=0.0)
        c2 = circle_curve(0.8, segments=12, z=1.0)
        loft_bm = loft_curves([c1, c2], steps=12, closed_v=True)
        self.assertTrue(loft_bm.validate_topology()["ok"])
        rev_bm = BezierSpline([[0.5, 0, 0], [0.8, 0, 0.5], [0.4, 0, 1.0]]).revolve(steps=12, samples=10)
        self.assertTrue(rev_bm.validate_topology()["ok"])
        def_bm = bz.deform_mesh(BMesh.create_cube((2.0, 0.2, 0.2)))
        self.assertTrue(def_bm.validate_topology()["ok"])

        # 09.14 Trim & Intersection
        trimmed = bz.trim(0.2, 0.8)
        self.assertGreater(len(trimmed.points), 2)
        line_a = BezierSpline([[-1, 0, 0], [1, 0, 0]])
        line_b = BezierSpline([[0, -1, 0], [0, 1, 0]])
        hits = intersect_curves(line_a, line_b, tolerance=0.05)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0][0], 0.0, places=2)

        # 09.16 SVG Import
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
            <path d="M 10 10 L 50 10 C 60 20 60 40 50 50 Q 30 60 10 50 Z"/>
            <rect x="60" y="10" width="20" height="30"/>
            <circle cx="80" cy="80" r="10"/>
            <polygon points="10,80 30,80 20,95"/>
        </svg>"""
        svg_curves = import_svg(svg, scale=0.01)
        self.assertEqual(len(svg_curves), 4)

        # 09.17 3D Text
        tbm = text_3d("A3", size=1.0, depth=0.1, resolution=10)
        self.assertTrue(tbm.validate_topology()["ok"])
        self.assertGreater(len(tbm.faces), 10)


class TestV26UVSculptAndBaking(unittest.TestCase):
    def test_uv_manager_full_workflow(self):
        # 10.01 - 10.18
        bm = BMesh.create_cube((2.0, 2.0, 2.0))
        uv = UVManager(bm)
        # Multi-UV channels (10.02)
        uv.add_channel("Lightmap", activate=True)
        self.assertEqual(uv.channels(), ["Lightmap", "UVMap"])
        uv.set_active("UVMap")

        # Seams, Pin, ABF, Conformal, Smart UV (10.03 - 10.06, 10.11)
        uv.mark_seam(bm.edges[:4])
        self.assertTrue(bm.edges[0].seam)
        uv.clear_seam(bm.edges[:1])
        self.assertFalse(bm.edges[0].seam)
        uv.pin(bm.loops[:2])
        self.assertEqual(uv.unwrap_abf()["method"], "abf")
        uv.unpin(bm.loops[:2])
        self.assertEqual(uv.unwrap_conformal()["method"], "conformal")
        smart = uv.smart_uv_project(angle_limit_deg=60.0, margin=0.02)
        self.assertEqual(smart["islands"], 6)

        # Auto-fix, pack, texel density (10.08 - 10.10, 10.13, 10.16, 10.18)
        rep = uv.auto_fix(overlaps=True, max_stretch=0.15, texel_density=512.0, texture_size=1024)
        self.assertEqual(rep["overlaps"], 0)
        self.assertAlmostEqual(rep["texel_density"], 512.0, delta=5.0)

        # UDIM, Trimsheet, Stitch/Weld, Transfer (10.12, 10.14, 10.15, 10.17)
        u_off, v_off = uv.assign_udim(0, tile=1002)
        self.assertEqual((u_off, v_off), (1, 0))
        uv.apply_trimsheet(1, (0.0, 0.0, 0.5, 0.25))
        uv.stitch_weld(tolerance=0.01)
        dst = BMesh.create_cube((2.0, 2.0, 2.0))
        self.assertGreater(transfer_uv(bm, dst), 0)

    def test_sculpt_v2_all_brushes_layers_retopo_and_region(self):
        # 11.01 - 11.20
        bm = BMesh.create_cube((2.0, 2.0, 2.0))
        sc = SculptSession(bm)
        # 11.02 Multires
        lvl = sc.multires_subdivide()
        self.assertEqual(lvl, 1)
        self.assertEqual(len(sc.bm.faces), 24)
        # 11.01 Dyntopo
        splits = sc.dyntopo_subdivide([0, 0, 1.0], radius=2.0, detail_size=0.4)
        self.assertGreater(splits, 0)
        # 11.03 & 11.04 Face Sets & Auto-mask
        sc.assign_face_set(sc.bm.faces[:4], 1)
        # 11.14 Sculpt Layer
        sc.add_layer("detail", strength=1.0)
        # All brushes (11.05 - 11.13)
        alpha = np.ones((8, 8), dtype=np.float32)
        for brush in ("boundary", "elastic_deform", "pose", "cloth", "clay_strips", "layer", "multiplane_scrape", "texture", "alpha"):
            sc.stroke(
                brush,
                [0.0, 0.0, 1.0],
                radius=1.5,
                strength=0.05,
                delta=[0.0, 0.0, 0.1],
                symmetry="x",
                texture_fn=lambda _p: 0.8 if brush == "texture" else 1.0,
                alpha_mask=alpha if brush == "alpha" else None,
                auto_mask="face_set" if brush == "layer" else None,
                face_set=1 if brush == "layer" else None,
                layer="detail" if brush == "clay_strips" else None,
            )
        self.assertGreater(sc.bake_layers(), 0)
        # 11.15 Curve detailing
        self.assertGreater(sc.detail_along_curve([[0, 0, 1], [0.5, 0, 1]], brush="clay_strips", radius=0.8, strength=0.02), 0)
        # 11.20 Semantic region sculpting
        up_faces = sc.bm.faces.select(orientation="up", angle_deg=45.0)
        self.assertGreater(sc.region(up_faces, operation="inflate", strength=0.05, symmetry="x"), 0)
        # 11.16 - 11.19 Local adaptive remesh & quad remesh with guides
        loc_r = sc.local_adaptive_remesh([0, 0, 1], radius=1.0, detail_size=0.3)
        self.assertTrue(loc_r["topology"]["ok"])
        rem = sc.quad_remesh(target_size=0.7, guides=[[[0, 0, 1], [0.5, 0, 1]]], preserve_edge_flow=True)
        self.assertEqual(rem.validate_topology()["quads"], len(rem.faces))

    def test_baking_painting_decals_and_masks(self):
        # 13.01 - 13.17
        lo = BMesh.create_cube((2.0, 2.0, 2.0))
        UVManager(lo).smart_uv_project(margin=0.03)
        hi = BMesh.create_cube((2.0, 2.0, 2.0))
        sc = SculptSession(hi)
        sc.multires_subdivide()
        sc.stroke("inflate", [0, 0, 1.0], radius=1.5, strength=0.1)

        baker = TextureBaker()
        maps = baker.bake_high_to_low(hi, lo, size=48, cage_offset=0.05, padding=2)
        self.assertEqual(set(maps.keys()), set(TextureBaker.ALL_MAPS))
        self.assertGreater(int(maps["normal"].sum()), 0)
        self.assertGreater(int(maps["lightmap"].sum()), 0)

        with tempfile.TemporaryDirectory() as td:
            exported = baker.export_pbr_set(maps, td, prefix="test")
            self.assertEqual(len(exported), 9)
            self.assertTrue(Path(exported["normal"]).is_file())

            # 13.14 - 13.16 Texture Painter, Projection, Decal
            painter = TexturePainter(64, 64)
            painter.paint_stroke([(0.2, 0.2), (0.8, 0.8)], color=(255, 40, 40), radius_px=6, opacity=0.9)
            painter.project_image(np.full((16, 16, 3), (40, 200, 80), dtype=np.uint8), uv_rect=(0.0, 0.0, 0.25, 0.25))
            decal = np.full((16, 16, 4), (255, 255, 0, 200), dtype=np.uint8)
            painter.apply_decal(decal, (0.5, 0.5), (0.25, 0.25), rotation_deg=30.0)
            saved_p = painter.save(Path(td) / "painted.png")
            self.assertTrue(Path(saved_p).is_file())

        # 13.17 Procedural masks
        for kind in ("curvature", "height", "wear", "dirt"):
            mask = generate_procedural_mask(lo, kind=kind, size=32)
            self.assertEqual(mask.shape, (32, 32))

    def test_mcp_codemode_v26_modeling_pro(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "mcp_v26"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    code = """
c = scene.curve_bezier([[0, 0, 0], [1, 1, 0], [2, 0, 0]])
pipe = c.bevel_profile(0.05, segments=6, steps=12)
rep = scene.uv(pipe).auto_fix(overlaps=True, max_stretch=0.5, texel_density=256)
result = {"faces": len(pipe.faces), "overlaps": rep["overlaps"]}
"""
                    r = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(r.is_error, r.content)
                    out = json.loads(r.content[0].text)
                    self.assertGreater(out["result"]["faces"], 20)
                    self.assertEqual(out["result"]["overlaps"], 0)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
