"""Comprehensive unit and MCP integration tests for Agent3D v2.2:
- Section 2 (02.01 - 02.24): BMesh half-edge topology, quads/n-gons, modeling ops,
  crease/sharp/seam, vertex groups, custom attributes, stable UIDs & lineage.
- Section 27 (27.01 - 27.11): Semantic, geometric, spatial, pixel/mask, similarity,
  symmetry, repeating patterns, visibility, saved selections & topology-change recovery.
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
from agent3d.sdk import Scene
from agent3d.selection import (
    find_repeating_patterns,
    resolve_mesh_selection,
    save_mesh_selection,
    select_by_mask,
    select_by_pixel,
    select_mesh_faces,
    select_similar,
    select_symmetric,
    select_visibility,
)


class TestV22BMeshKernel(unittest.TestCase):
    def test_half_edge_quads_ngons_and_serialization(self):
        # 02.01, 02.02, 02.03, 02.20, 02.21, 02.22, 02.23
        bm = BMesh.create_cube(size=(2.0, 2.0, 2.0))
        self.assertEqual(len(bm.verts), 8)
        self.assertEqual(len(bm.edges), 12)
        self.assertEqual(len(bm.faces), 6)
        self.assertEqual(len(bm.loops), 24)
        self.assertTrue(all(f.is_quad for f in bm.faces))

        # Verify radial half-edge links (every cube edge has 2 incident loops in a radial ring)
        for e in bm.edges:
            self.assertEqual(len(e.link_loops), 2)
            lp0, lp1 = e.link_loops
            self.assertIs(lp0.radial_next, lp1)
            self.assertIs(lp1.radial_next, lp0)
            self.assertEqual(len(e.link_faces), 2)

        # True n-gon preservation (pentagon) without premature triangulation
        ngon_bm = BMesh("pentagon")
        pvs = [
            ngon_bm.add_vert((np.cos(a), np.sin(a), 0.0))
            for a in np.linspace(0, 2 * np.pi, 5, endpoint=False)
        ]
        pf = ngon_bm.add_face(pvs)
        self.assertTrue(pf.is_ngon)
        self.assertEqual(len(pf.verts), 5)
        tri = ngon_bm.to_triangles()
        self.assertEqual(len(tri["triangles"]), 3)  # triangulated only on export
        self.assertEqual(len(pf.verts), 5)  # still an n-gon in BMesh!

        # Crease, sharp, seam (02.21), vertex groups (02.22), custom attributes (02.23)
        bm.edges[0].crease = 0.75
        bm.edges[0].sharp = True
        bm.edges[0].seam = True
        bm.vertex_groups.set_weight("top_ring", bm.verts[4], 0.8)
        bm.attributes.create("wear", domain="face", data_type="float", default=0.0)
        bm.attributes.set("wear", bm.faces[0], 0.65)
        bm.attributes.set("corner_tint", bm.loops[0], [1.0, 0.5, 0.2], domain="corner")

        # Round-trip serialization preserves quads, flags, groups, attributes
        restored = BMesh.from_dict(bm.to_dict())
        self.assertEqual(len(restored.faces), 6)
        self.assertTrue(all(f.is_quad for f in restored.faces))
        self.assertAlmostEqual(restored.edges[0].crease, 0.75)
        self.assertTrue(restored.edges[0].sharp and restored.edges[0].seam)
        self.assertAlmostEqual(restored.vertex_groups.get_weight("top_ring", restored.verts[4]), 0.8)
        self.assertAlmostEqual(restored.attributes.get("wear", restored.faces[0]), 0.65)

    def test_edge_loop_ring_loop_cut_bisect_knife(self):
        # 02.05, 02.06, 02.07
        grid = BMesh.create_grid(nx=4, ny=4, size_x=4.0, size_y=4.0)
        # Find an interior edge
        interior_e = next(e for e in grid.edges if not e.is_boundary)
        loop = grid.edges.loop(interior_e)
        ring = grid.edges.ring(interior_e)
        self.assertGreaterEqual(len(loop), 3)
        self.assertGreaterEqual(len(ring), 4)

        # Loop cut on cube (02.06)
        cube = BMesh.create_cube(size=(2.0, 2.0, 2.0))
        cuts = cube.loop_cut(cube.edges[0], cuts=2)
        self.assertGreaterEqual(len(cuts), 4)
        self.assertTrue(cube.validate_topology()["ok"])
        self.assertEqual(cube.validate_topology()["quads"], len(cube.faces))

        # Bisect with clear_outer and fill (02.07)
        c2 = BMesh.create_cube(size=(2.0, 2.0, 2.0))
        cut_edges = c2.bisect((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), clear_outer=True, fill=True)
        self.assertGreaterEqual(len(cut_edges), 4)
        self.assertTrue(all(v.co[2] <= 1e-6 for v in c2.verts))
        self.assertTrue(c2.validate_topology()["ok"])

        # Knife cut (02.07)
        g2 = BMesh.create_grid(nx=2, ny=2, size_x=2.0, size_y=2.0)
        before_f = len(g2.faces)
        g2.knife([(-1.0, -0.3, 0.0), (1.0, 0.3, 0.0)], (0.0, 0.0, 1.0))
        self.assertGreater(len(g2.faces), before_f)

    def test_inset_extrude_bridge_merge_dissolve_split_separate_fill_poke_spin_slide_proportional(self):
        # 02.08, 02.10, 02.11, 02.16, 02.24
        bm = BMesh.create_cube(size=(2.0, 2.0, 2.0))
        top_orig = bm.faces.select(orientation="top")
        self.assertEqual(len(top_orig), 1)
        orig_uid = top_orig[0].uid
        inset_f = top_orig.inset(0.25)
        self.assertEqual(len(inset_f), 1)
        # Lineage tracks parent face -> inner + ring faces (02.24)
        descendants = bm.resolve_uid(orig_uid)
        self.assertEqual(len(descendants), 5)

        ext = inset_f.extrude_individual(0.4)
        self.assertEqual(len(ext), 1)
        self.assertAlmostEqual(float(ext[0].center[2]), 1.4, places=5)

        # Extrude along normals on multiple faces (02.10)
        side_faces = bm.faces.select(normal=[0, -1, 0])
        ext_n = side_faces.extrude_along_normals(0.2)
        self.assertEqual(len(ext_n), len(side_faces))

        # Poke faces (02.16)
        poked = ext.poke(offset=0.1)
        self.assertEqual(len(poked), 4)
        self.assertTrue(bm.validate_topology()["ok"])

        # Bridge edge loops (02.09)
        br = BMesh("bridge")
        r1 = [br.add_vert((x, y, 0.0)) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
        r2 = [br.add_vert((x, y, 2.0)) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
        for i in range(4):
            br.add_edge(r1[i], r1[(i + 1) % 4])
            br.add_edge(r2[i], r2[(i + 1) % 4])
        bridged = br.bridge_edge_loops(r1, r2, segments=2)
        self.assertEqual(len(bridged), 8)

        # Merge by distance (02.12)
        m_bm = BMesh.create_grid(nx=1, ny=1, size_x=1.0, size_y=1.0)
        dup_vs = [m_bm.add_vert(v.co + np.array([1e-6, 0.0, 0.0])) for v in list(m_bm.verts)]
        m_bm.add_face(dup_vs)
        merged = m_bm.merge_by_distance(1e-4)
        self.assertEqual(merged["merged_verts"], 4)
        self.assertEqual(merged["remaining_verts"], 4)

        # Dissolve edge & vert & faces (02.13)
        dg = BMesh.create_grid(nx=2, ny=2, size_x=2.0, size_y=2.0)
        center_v = next(v for v in dg.verts if abs(v.co[0]) < 1e-6 and abs(v.co[1]) < 1e-6)
        dv = dg.dissolve_verts([center_v])
        self.assertEqual(dv["dissolved_verts"], 1)
        self.assertEqual(len(dg.faces), 1)
        self.assertEqual(len(dg.faces[0].verts), 8)  # 8-gon preserved!

        dg2 = BMesh.create_grid(nx=2, ny=1, size_x=2.0, size_y=1.0)
        mid_e = next(e for e in dg2.edges if not e.is_boundary)
        de = dg2.dissolve_edges([mid_e])
        self.assertEqual(de["dissolved_edges"], 1)
        self.assertEqual(len(dg2.faces), 1)

        # Split & Separate (02.14)
        sp_bm = BMesh.create_grid(nx=2, ny=1, size_x=2.0, size_y=1.0)
        v_before = len(sp_bm.verts)
        sp_bm.faces[:1]
        sp_bm.split_faces([sp_bm.faces[0]])
        self.assertEqual(len(sp_bm.verts), v_before + 2)
        part = sp_bm.separate_faces([sp_bm.faces[0]])
        self.assertEqual(len(part.faces), 1)
        self.assertEqual(len(sp_bm.faces), 1)

        # Grid fill (02.15)
        gf = BMesh("grid_fill")
        sa = [gf.add_vert((i, 0.0, 0.0)) for i in range(4)]
        sb = [gf.add_vert((i, 3.0, 0.0)) for i in range(4)]
        filled = gf.grid_fill(sa, sb)
        self.assertEqual(len(filled), 9)

        # Spin & Screw (02.17)
        spn = BMesh("lathe")
        prof = [spn.add_vert((0.5, 0.0, 0.0)), spn.add_vert((0.5, 0.0, 1.0))]
        spun = spn.spin(prof, axis=(0, 0, 1), steps=8)
        self.assertEqual(len(spun), 8)
        scr = BMesh("helix")
        prof2 = [scr.add_vert((0.5, 0.0, 0.0)), scr.add_vert((0.6, 0.0, 0.1))]
        screwed = scr.screw(prof2, axis=(0, 0, 1), steps=8, screw_offset=0.5, turns=2)
        self.assertEqual(len(screwed), 16)

        # Vertex slide, Edge slide, Proportional move (02.18, 02.19)
        sl = BMesh.create_grid(nx=2, ny=2, size_x=2.0, size_y=2.0)
        v0 = sl.verts[0]
        e0 = v0.link_edges[0]
        old_co = v0.co.copy()
        sl.vertex_slide(v0, e0, factor=0.5)
        self.assertFalse(np.allclose(v0.co, old_co))

        sl2 = BMesh.create_grid(nx=4, ny=4, size_x=4.0, size_y=4.0)
        cv = next(v for v in sl2.verts if abs(v.co[0]) < 1e-6 and abs(v.co[1]) < 1e-6)
        affected = sl2.proportional_move([cv], [0.0, 0.0, 1.0], radius=1.5, falloff="smooth")
        self.assertGreater(affected, 1)
        self.assertAlmostEqual(float(cv.co[2]), 1.0)


class TestV22SemanticSelectionAndIntegration(unittest.TestCase):
    def test_section27_mesh_selection_features(self):
        # 27.01, 27.04, 27.05, 27.06, 27.07, 27.08, 27.09, 27.10, 27.11
        bm = BMesh.create_cube(size=(2.0, 2.0, 2.0))
        cam = {"at": [0.0, -5.0, 0.0], "look": [0.0, 0.0, 0.0], "fov": 45.0}

        # 27.04 Pixel pick hits front face (-Y)
        hit = select_by_pixel(bm, 320, 240, (640, 480), cam)
        self.assertEqual(len(hit), 1)
        self.assertAlmostEqual(float(hit[0].normal[1]), -1.0, places=3)

        # 27.05 Mask selection
        mask = np.zeros((480, 640), dtype=np.uint8)
        mask[200:280, 280:360] = 1
        masked = select_by_mask(bm, mask, (640, 480), cam)
        self.assertGreaterEqual(len(masked), 1)

        # 27.06 Similar faces (all 6 faces of cube are identical squares)
        sim = select_similar(bm, bm.faces[0], tolerance=0.05)
        self.assertEqual(len(sim), 6)

        # 27.07 Symmetric elements across X=0
        right_f = bm.faces.select(normal=[1, 0, 0])
        sym = select_symmetric(bm, right_f, axis="x", origin=0.0)
        self.assertEqual(len(sym), 1)
        self.assertAlmostEqual(float(sym[0].normal[0]), -1.0, places=3)

        # 27.08 Repeating patterns
        patterns = find_repeating_patterns(bm, tolerance=0.05)
        self.assertEqual(patterns[0]["count"], 6)

        # 27.09 Visibility (front face visible, back face occluded)
        vis = select_visibility(bm, cam, size=(640, 480))
        self.assertEqual(len(vis["visible"]), 1)
        self.assertEqual(len(vis["occluded"]), 5)

        # 27.10 & 27.11 Saved selection + topology-change recovery with ambiguity report
        save_mesh_selection(bm, "front_wall", hit)
        hit.inset(0.2)  # splits front_wall into 5 descendant faces!
        resolved = resolve_mesh_selection(bm, "front_wall")
        self.assertEqual(len(resolved["resolved_uids"]), 5)
        self.assertEqual(len(resolved["ambiguous"]), 1)
        self.assertEqual(resolved["ambiguous"][0]["reason"], "split_into_multiple_descendants")

    def test_scene_edit_mesh_checklist_example_and_control_scenario(self):
        # Checklist Section 2 example + Section 27 control scenario:
        # "replace material of all 2nd-floor windows except those facing the courtyard"
        with tempfile.TemporaryDirectory() as td:
            with Scene(Path(td) / "bmesh_proj") as s:
                s.apply(
                    {
                        "mode": "solid",
                        "params": {},
                        "objects": {
                            "building": {
                                "shape": ["box", 4.0, 4.0, 4.0],
                                "at": [0.0, 0.0, 2.0],
                                "material": {"preset": "concrete"},
                            },
                            "win_f1_street": {"shape": ["box", 0.8, 0.1, 1.0], "at": [0.0, -2.1, 1.5], "rotate": [0, 0, 0], "material": {"preset": "glass"}},
                            "win_f2_street": {"shape": ["box", 0.8, 0.1, 1.0], "at": [0.0, -2.1, 4.2], "rotate": [0, 0, 0], "material": {"preset": "glass"}},
                            "win_f2_east": {"shape": ["box", 0.8, 0.1, 1.0], "at": [2.1, 0.0, 4.2], "rotate": [0, 0, 90], "material": {"preset": "glass"}},
                            "win_f2_courtyard": {"shape": ["box", 0.8, 0.1, 1.0], "at": [0.0, 2.1, 4.2], "rotate": [0, 0, 180], "material": {"preset": "glass"}},
                        },
                        "semantics": {
                            "win_f1_street": {"role": "window", "tags": ["floor1"]},
                            "win_f2_street": {"role": "window", "tags": ["floor2"]},
                            "win_f2_east": {"role": "window", "tags": ["floor2"]},
                            "win_f2_courtyard": {"role": "window", "tags": ["floor2"]},
                        },
                    }
                )

                # Control scenario: 2nd-floor windows NOT facing courtyard at (0, 6, 4.2)
                sel = s.select(
                    type="object",
                    role="window",
                    height=(3.0, 5.5),
                    exclude_facing=[0.0, 6.0, 4.2],
                )
                self.assertEqual(sorted(sel["ids"]), ["win_f2_east", "win_f2_street"])
                s.save_selection("street_f2_windows", sel)
                self.assertEqual(s.get_selection("street_f2_windows")["ids"], sel["ids"])
                for wid in sel["ids"]:
                    s.set_material(wid, preset="gold")

                # Section 2 checklist example via scene.edit_mesh
                with s.edit_mesh("building") as mesh:
                    faces = mesh.faces.select(normal=[0, -1, 0], height=(1.0, 3.0))
                    self.assertEqual(len(faces), 1)
                    windows = faces.inset(0.12)
                    windows.extrude(-0.25)
                    windows.material("glass")
                    mesh.edges.boundary(windows).bevel(width=0.015, segments=2)

                # Re-opening edit_mesh must preserve quad topology (not triangulated!)
                with s.edit_mesh("building", commit=False) as mesh2:
                    topo = mesh2.validate_topology()
                    self.assertTrue(topo["ok"])
                    self.assertGreater(topo["quads"], 10)
                    glass_faces = mesh2.faces.select(material="glass")
                    self.assertGreaterEqual(len(glass_faces), 1)

                # Scene-level face selection on edited mesh
                face_sel = s.select(type="face", object="building", orientation="up", area_gt=1.0)
                self.assertGreaterEqual(face_sel["count"], 1)

    def test_mcp_codemode_edit_mesh_and_select(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "mcp_v22"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    code = """
scene.apply({
    "mode": "solid",
    "params": {},
    "objects": {
        "house": {"shape": ["box", 3.0, 3.0, 3.0], "at": [0.0, 0.0, 1.5], "material": {"preset": "concrete"}},
    },
})
with scene.edit_mesh("house") as mesh:
    top = mesh.faces.select(orientation="up")
    inner = top.inset(0.3)
    inner.extrude(0.4)
    inner.material("copper")
sel = scene.select(type="face", object="house", orientation="up", area_gt=0.5)
result = {"rev": scene.revision, "up_faces": sel["count"]}
"""
                    res = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(res.is_error, res.content)
                    out = json.loads(res.content[0].text)
                    self.assertEqual(out["result"]["rev"], 2)
                    self.assertGreaterEqual(out["result"]["up_faces"], 1)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
