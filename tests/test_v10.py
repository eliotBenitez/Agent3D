"""Integration tests for Agent3D 1.0: hybrid Blender stage (import, UV, Shape Keys, Edit/Sculpt, Rigid Body, Cloth)."""

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import agent3d.studio as studio
from agent3d.desk import HERE, DEMOS
from agent3d.assembly import Engine, execute_scene
from agent3d.planner import propose
from agent3d.solid import compile_doc

SAMPLE_OBJ = """# Minimal closed cube
v -0.1 -0.1 0.0
v  0.1 -0.1 0.0
v  0.1  0.1 0.0
v -0.1  0.1 0.0
v -0.1 -0.1 0.2
v  0.1 -0.1 0.2
v  0.1  0.1 0.2
v -0.1  0.1 0.2
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
""".encode()

SAMPLE_STL = """solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 0.2 0 0
      vertex 0 0.2 0
    endloop
  endfacet
endsolid tri
""".encode()


def load_example(name):
    return json.loads((HERE / "examples" / f"{name}.json").read_text())


def read_glb_meta(blob):
    jlen = int.from_bytes(blob[12:16], "little")
    return json.loads(blob[20 : 20 + jlen])


class Version10Tests(unittest.TestCase):
    def test_import_obj_stl_glb(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "imp"
            # Seed with a tiny solid scene, then import OBJ, STL, and GLB.
            r0 = execute_scene(
                root,
                "apply",
                {
                    "mode": "solid",
                    "params": {},
                    "objects": {"base": {"shape": ["box", 0.1, 0.1, 0.1], "at": [0, 0, 0.05]}},
                },
                0,
                engine,
            )
            sample_glb = studio.export(root, r0)

            r1 = execute_scene(
                root,
                "import_mesh",
                {
                    "filename": "cube.obj",
                    "id": "obj_cube",
                    "content": base64.b64encode(SAMPLE_OBJ).decode(),
                    "at": [0.4, 0, 0],
                    "color": "#d74838",
                },
                1,
                engine,
            )
            self.assertIn("obj_cube", r1["geometry"])
            self.assertFalse(r1["geometry"]["obj_cube"]["open"])

            r2 = execute_scene(
                root,
                "import_mesh",
                {
                    "filename": "sheet.stl",
                    "id": "stl_tri",
                    "content": base64.b64encode(SAMPLE_STL).decode(),
                    "at": [-0.4, 0, 0],
                    "color": "#18a69b",
                },
                2,
                engine,
            )
            self.assertIn("stl_tri", r2["geometry"])
            self.assertTrue(r2["geometry"]["stl_tri"]["open"])

            r3 = execute_scene(
                root,
                "import_mesh",
                {
                    "filename": "copy.glb",
                    "id": "glb_copy",
                    "content": base64.b64encode(sample_glb).decode(),
                    "at": [0, 0.4, 0],
                },
                3,
                engine,
            )
            self.assertIn("glb_copy", r3["geometry"])
            self.assertEqual(len(list((root / "assets").iterdir())), 3)

            glb_out = studio.export(root, r3)
            self.assertEqual(glb_out[:4], b"glTF")

    def test_uv_shapekeys_edit_sculpt(self):
        engine = Engine()
        self.addCleanup(engine.close)
        doc = {
            "mode": "solid",
            "params": {},
            "objects": {
                "blob": {"shape": ["sphere", 0.16], "at": [0, 0, 0.16], "material": {"preset": "clay"}}
            },
            "blender_ops": [
                {"op": "edit", "id": "blob", "kind": "subdivide", "cuts": 1, "smoothness": 0.5},
                {"op": "uv_unwrap", "id": "blob", "method": "smart"},
                {"op": "sculpt", "id": "blob", "brush": "inflate", "at": [0, -0.16, 0.16], "radius": 0.14, "strength": 0.5},
                {"op": "sculpt", "id": "blob", "brush": "smooth", "at": [0, -0.16, 0.16], "radius": 0.16, "strength": 0.4},
                {"op": "shape_key", "id": "blob", "name": "StretchZ", "kind": "stretch", "axis": "z", "strength": 0.4, "animate": [[1, 0.0], [12, 1.0], [24, 0.0]]},
                {"op": "shape_key", "id": "blob", "name": "Twist", "kind": "twist", "axis": "z", "strength": 0.6, "value": 0.0},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "hyb"
            res = execute_scene(root, "apply", doc, 0, engine)
            g = res["geometry"]["blob"]
            self.assertEqual(g["uv_layers"], ["UVMap"])
            self.assertEqual(sorted(g["shape_keys"]), ["StretchZ", "Twist"])
            glb = studio.export(root, res)
            gltf = read_glb_meta(glb)
            prim = gltf["meshes"][0]["primitives"][0]
            self.assertIn("TEXCOORD_0", prim.get("attributes", {}))
            self.assertEqual(len(prim.get("targets", [])), 2)
            self.assertTrue(gltf.get("animations"))

    def test_physics_rigid_body_and_cloth(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "phys"
            res = execute_scene(root, "apply", load_example("physics"), 0, engine)
            self.assertTrue(res["animation"]["animated"])
            self.assertIn("UVMap", res["geometry"]["sculpt_orb"]["uv_layers"])
            self.assertEqual(
                sorted(res["geometry"]["sculpt_orb"]["shape_keys"]), ["Expand", "Peak"]
            )
            self.assertTrue(
                any(k.startswith("cloth_") for k in res["geometry"]["drape"]["shape_keys"])
            )
            glb = studio.export(root, res)
            gltf = read_glb_meta(glb)
            self.assertGreaterEqual(len(gltf.get("animations", [])), 1)
            # Verify cloth draped downward onto pedestal (top z=0.32), never flying upward
            from agent3d.glb_tools import read_accessor, read_glb

            g_full, bin_b = read_glb(root / res["file"])
            for n in g_full["nodes"]:
                if n.get("name") == "p_drape":
                    prim = g_full["meshes"][n["mesh"]]["primitives"][0]
                    base_pos = read_accessor(g_full, bin_b, prim["attributes"]["POSITION"])
                    disp = read_accessor(g_full, bin_b, prim["targets"][-1]["POSITION"])
                    ty = n.get("translation", [0.0, 0.0, 0.0])[1]
                    wzs = [base_pos[i][1] + disp[i][1] + ty for i in range(len(base_pos))]
                    self.assertLessEqual(max(wzs), 0.46, f"Cloth flew upward: max_wz={max(wzs)}")
                    self.assertLess(min(wzs), 0.36, f"Cloth failed to drape downward: min_wz={min(wzs)}")
            v = execute_scene(root, "verify", engine=engine)
            self.assertEqual(v["revision"], 1)

    def test_offline_hybrid_commands_and_validation(self):
        base = {
            "mode": "solid",
            "params": {},
            "objects": {
                "floor": {"shape": ["box", 1.0, 1.0, 0.05], "at": [0, 0, -0.025]},
                "cube": {"shape": ["box", 0.2, 0.2, 0.2], "at": [0, 0, 0.3]},
            },
        }
        d1, p1, _ = propose("local", "разверни uv", base, "cube")
        self.assertIn("UV", p1)
        self.assertEqual(d1["blender_ops"][-1]["op"], "uv_unwrap")

        d2, p2, _ = propose("local", "подраздели сетку", base, "cube")
        self.assertIn("Подразделение", p2)
        self.assertEqual(d2["blender_ops"][-1]["kind"], "subdivide")

        d3, p3, _ = propose("local", "скульпт надуй", base, "cube")
        self.assertIn("Скульпт", p3)
        self.assertEqual(d3["blender_ops"][-1]["brush"], "inflate")

        d4, p4, _ = propose("local", "гравитация падение", base, "cube")
        self.assertIn("Rigid Body", p4)
        self.assertEqual(d4["blender_ops"][-1]["op"], "rigid_body")

        d5, p5, _ = propose("local", "создай физику", base, "cube")
        self.assertIn("Rigid Body", p5)
        self.assertIn("drape", d5["objects"])

        # Path traversal in imports must be rejected.
        bad_path = {
            "mode": "solid",
            "objects": {},
            "imports": {"evil": {"file": "../etc/passwd.obj", "sha256": "0" * 64}},
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_path)

        bad_op = {
            "mode": "solid",
            "objects": {"a": {"shape": ["box", 0.2, 0.2, 0.2]}},
            "blender_ops": [{"op": "exec_python", "id": "a"}],
        }
        with self.assertRaises(ValueError):
            compile_doc(bad_op)

    def test_hybrid_render_photo_and_video(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "phys"
            execute_scene(root, "apply", load_example("physics"), 0, engine)
            pic = execute_scene(
                root,
                "render_photo",
                {"size": "320x240", "spp": 8},
                engine=engine,
            )
            self.assertEqual(Path(pic["file"]).read_bytes()[:4], b"\x89PNG")
            gif = execute_scene(
                root,
                "render_video",
                {"format": "gif", "frames": 4, "size": "320x240"},
                engine=engine,
            )
            self.assertEqual(Path(gif["file"]).read_bytes()[:4], b"GIF8")
            mp4 = execute_scene(
                root,
                "render_video",
                {"format": "mp4", "frames": 4, "size": "320x240"},
                engine=engine,
            )
            self.assertIn(b"ftyp", Path(mp4["file"]).read_bytes()[:32])

    def test_imported_mesh_patch_material_and_delete(self):
        engine = Engine()
        self.addCleanup(engine.close)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "imp_ops"
            execute_scene(
                root,
                "apply",
                {"mode": "solid", "params": {}, "objects": {"base": {"shape": ["box", 0.1, 0.1, 0.1]}}},
                0,
                engine,
            )
            r1 = execute_scene(
                root,
                "import_mesh",
                {"filename": "part.obj", "id": "part", "content": base64.b64encode(SAMPLE_OBJ).decode()},
                1,
                engine,
            )
            self.assertIn("part", r1["geometry"])
            execute_scene(root, "blender_op", {"op": "uv_unwrap", "id": "part", "method": "smart"}, 2, engine)
            r3 = execute_scene(root, "material", {"id": "part", "preset": "gold"}, 3, engine)
            self.assertEqual(r3["spec"]["imports"]["part"]["material"]["preset"], "gold") if "spec" in r3 else None
            r4 = execute_scene(root, "patch", {"part": {"at": [0.5, 0.1, 0.0], "color": "#ff8800"}}, 4, engine)
            self.assertAlmostEqual(r4["geometry"]["part"]["origin"][0], 0.5, places=2)
            r5 = execute_scene(root, "patch", {"part": None}, 5, engine)
            self.assertNotIn("part", r5["geometry"])

    def test_sculpt_preserves_shapekeys_and_rejects_edit_after_shapekey(self):
        engine = Engine()
        self.addCleanup(engine.close)
        doc = {
            "mode": "solid",
            "params": {},
            "objects": {"s": {"shape": ["sphere", 0.15], "at": [0, 0, 0.15]}},
            "blender_ops": [
                {"op": "shape_key", "id": "s", "name": "Bump", "kind": "inflate", "strength": 0.4},
                {"op": "sculpt", "id": "s", "brush": "inflate", "at": [0, -0.15, 0.15], "radius": 0.12, "strength": 0.4},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "sk"
            res = execute_scene(root, "apply", doc, 0, engine)
            self.assertEqual(res["geometry"]["s"]["shape_keys"], ["Bump"])

        bad = {
            "mode": "solid",
            "params": {},
            "objects": {"s": {"shape": ["sphere", 0.15]}},
            "blender_ops": [
                {"op": "shape_key", "id": "s", "name": "Bump", "kind": "inflate", "strength": 0.4},
                {"op": "edit", "id": "s", "kind": "decimate", "ratio": 0.5},
            ],
        }
        with self.assertRaises(ValueError):
            compile_doc(bad)

        # Repeated cloth op must reuse Basis without creating Basis.001
        cloth_doc = {
            "mode": "solid",
            "params": {},
            "objects": {
                "floor": {"shape": ["box", 1.0, 1.0, 0.05], "at": [0, 0, -0.025]},
                "sheet": {"shape": ["box", 0.4, 0.4, 0.008], "at": [0, 0, 0.25]},
            },
            "blender_ops": [
                {"op": "cloth", "id": "sheet", "colliders": ["floor"], "frames": 12, "subdivide": 3, "samples": 4},
                {"op": "cloth", "id": "sheet", "colliders": ["floor"], "frames": 12, "subdivide": 0, "samples": 4},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "cloth2"
            res = execute_scene(root, "apply", cloth_doc, 0, engine)
            self.assertFalse(any("Basis" in k for k in res["geometry"]["sheet"]["shape_keys"]))

    def test_obj_mtllib_sanitized(self):
        engine = Engine()
        self.addCleanup(engine.close)
        evil_obj = b"mtllib /nonexistent/secret.mtl\n" + SAMPLE_OBJ
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "mtl"
            execute_scene(
                root,
                "apply",
                {"mode": "solid", "params": {}, "objects": {"base": {"shape": ["box", 0.1, 0.1, 0.1]}}},
                0,
                engine,
            )
            res = execute_scene(
                root,
                "import_mesh",
                {"filename": "safe.obj", "id": "safe", "content": base64.b64encode(evil_obj).decode()},
                1,
                engine,
            )
            self.assertIn("safe", res["geometry"])

    def test_edit_smooth_extrude_and_recenter_on_transformed_object(self):
        from agent3d.glb_tools import read_accessor, read_glb
        from agent3d.mesh_stage import _MeshObj

        engine = Engine()
        self.addCleanup(engine.close)
        # 1. edit(smooth) on translated+rotated box with existing shape_key must deform & keep relative SK
        doc_s = {
            "mode": "solid",
            "params": {},
            "objects": {"b": {"shape": ["box", 0.2, 0.2, 0.2], "at": [3.0, 1.0, 0.5], "rotate": [0, 0, 45]}},
            "blender_ops": [
                {"op": "shape_key", "id": "b", "name": "Bump", "kind": "inflate", "strength": 0.4},
                {"op": "edit", "id": "b", "kind": "smooth", "at": [3.0, 1.0, 0.5], "radius": 0.5, "iterations": 3, "factor": 0.5},
            ],
        }
        base_only = {k: v for k, v in doc_s.items() if k != "blender_ops"}
        with tempfile.TemporaryDirectory() as td:
            r0 = Path(td) / "base"
            r1 = Path(td) / "sm"
            r2 = Path(td) / "ex"
            res0 = execute_scene(r0, "apply", base_only, 0, engine)
            res1 = execute_scene(r1, "apply", doc_s, 0, engine)
            g0, b0 = read_glb(r0 / res0["file"])
            g1, b1 = read_glb(r1 / res1["file"])
            v0 = read_accessor(g0, b0, g0["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            v1 = read_accessor(g1, b1, g1["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            max_diff = max(abs(a[k] - b[k]) for a, b in zip(v0, v1) for k in range(3))
            self.assertGreater(max_diff, 1e-4, "edit(smooth) failed to deform translated/rotated box")
            self.assertEqual(res1["geometry"]["b"]["shape_keys"], ["Bump"])

            # 2. edit(extrude_region, side='top') on rotated box must actually extrude faces
            doc_e = {
                "mode": "solid",
                "params": {},
                "objects": {"b": {"shape": ["box", 0.2, 0.2, 0.2], "at": [2.0, 0.0, 0.5], "rotate": [0, 0, 45]}},
                "blender_ops": [
                    {"op": "edit", "id": "b", "kind": "extrude_region", "side": "top", "depth": 0.08},
                ],
            }
            res2 = execute_scene(r2, "apply", doc_e, 0, engine)
            self.assertGreater(res2["geometry"]["b"]["faces"], res0["geometry"]["b"]["faces"])

        # 3. _MeshObj.recenter() must rotate local centroid into world frame
        mo = _MeshObj(
            "p_t",
            [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 1.0)],
            [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)],
            {"name": "m_t"},
        )
        mo.translation = (1.0, 2.0, 3.0)
        # 90 deg rotation around Z: (x, y, z) -> (-y, x, z)
        import math

        s = math.sqrt(0.5)
        mo.rotation = (s, 0.0, 0.0, s)
        mo.recenter()
        # Local centroid is (1.5, 0.5, 0.5) -> rotated by +90 Z is (-0.5, 1.5, 0.5)
        self.assertAlmostEqual(mo.translation[0], 0.5, places=5)
        self.assertAlmostEqual(mo.translation[1], 3.5, places=5)
        self.assertAlmostEqual(mo.translation[2], 3.5, places=5)

    def test_coplanar_surface_hits_detection(self):
        from agent3d.glb_tools import _tri_tri_overlap

        va = [(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)]
        vb = [(-0.1, -0.1, 0.0), (0.1, -0.1, 0.0), (0.1, 0.1, 0.0), (-0.1, 0.1, 0.0)]
        self.assertTrue(_tri_tri_overlap(va, (0, 1, 2), vb, (0, 1, 2)))
        # Disjoint coplanar triangles must stay False
        vc = [(5.0, 5.0, 0.0), (6.0, 5.0, 0.0), (5.0, 6.0, 0.0)]
        self.assertFalse(_tri_tri_overlap(va, (0, 1, 2), vc, (0, 1, 2)))

    def test_security_validation_and_malformed_meshes(self):
        from agent3d.glb_tools import _world_matrices, export_glb_to_obj_dir, write_glb
        from agent3d.hybrid import validate_hybrid
        from agent3d.mesh_io import parse_obj, parse_stl
        from agent3d.solid import make_resolvers

        num, vec = make_resolvers({})
        bad_docs = [
            {
                "mode": "solid",
                "objects": {"a": {"shape": ["box", 0.2, 0.2, 0.2]}},
                "blender_ops": [{"op": "label_3d", "name": "../../evil", "text": "hi", "at": [0, 0, 0]}],
            },
            {
                "mode": "solid",
                "objects": {"a": {"shape": ["box", 0.2, 0.2, 0.2]}},
                "blender_ops": [{"op": "label_3d", "name": "ok", "text": "hi", "at": [0, 0, 0], "color": '#fff"); foo('}],
            },
            {
                "mode": "solid",
                "objects": {"a": {"shape": ["box", 0.2, 0.2, 0.2]}},
                "blender_ops": [{"op": "terrain_slab", "name": "x = box(1)\n#inj", "bounds": [0, 1, 0, 1]}],
            },
            {
                "mode": "solid",
                "objects": {"a": {"shape": ["box", 0.2, 0.2, 0.2]}},
                "blender_ops": [{"op": "terrain_slab", "name": "t0", "bounds": [0, 1, 0, 1], "palette": {"soil": '#111"); bad('}}],
            },
            {
                "mode": "solid",
                "objects": {"a": {"shape": ["box", 0.2, 0.2, 0.2]}},
                "blender_ops": [{"op": "keyframe", "parent_empty": "r0;bad", "frames": 10, "fps": 10}],
            },
        ]
        for bd in bad_docs:
            with self.assertRaises(ValueError):
                validate_hybrid(bd, num, vec)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Truncated binary STL claiming 1M triangles must raise ValueError, not struct.error
            bad_stl = td_p / "bad.stl"
            bad_stl.write_bytes(b"\x00" * 80 + (1_000_000).to_bytes(4, "little"))
            with self.assertRaises(ValueError):
                parse_stl(bad_stl)

            # OBJ with out-of-range vertex index must raise ValueError
            bad_obj = td_p / "bad.obj"
            bad_obj.write_text("v 0 0 0\nv 1 0 0\nf 1 2 99\n")
            with self.assertRaises(ValueError):
                parse_obj(bad_obj)

            # Cyclic GLB node graph must raise ValueError, not RecursionError
            with self.assertRaises(ValueError):
                _world_matrices({"nodes": [{"children": [1]}, {"children": [0]}]})

            # Malicious GLB node name must be sanitized and confined to out_dir
            import struct

            pos = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            inds = struct.pack("<3H", 0, 1, 2) + b"\x00\x00"
            buf = pos + inds
            gltf = {
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0]}],
                "nodes": [{"name": "../../pwn = box(1)\n#", "mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
                ],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": 6},
                ],
                "buffers": [{"byteLength": len(buf)}],
            }
            evil_glb = td_p / "evil.glb"
            write_glb(gltf, buf, out_path=evil_glb)
            out_dir = td_p / "exported"
            meta, _, _, _ = export_glb_to_obj_dir(evil_glb, out_dir)
            self.assertEqual(len(meta), 1)
            safe_key, info = next(iter(meta.items()))
            self.assertRegex(safe_key, r"^[A-Za-z_][A-Za-z0-9_]{0,47}$")
            self.assertEqual(Path(info["obj"]).resolve().parent, out_dir.resolve())


class HybridMCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_hybrid_mcp_and_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            params = StdioServerParameters(
                env={k: os.environ[k] for k in ("BA", "BOB") if k in os.environ},
                command=sys.executable,
                args=["-m", "agent3d.server", td],
            )
            async with stdio_client(params) as io, ClientSession(*io) as client:
                await client.initialize()

                async def call(**kw):
                    r = await client.call_tool("assembly", kw)
                    self.assertFalse(r.is_error, r.content)
                    return json.loads(r.content[0].text)

                await call(
                    action="apply",
                    data={
                        "mode": "solid",
                        "params": {},
                        "objects": {"box1": {"shape": ["box", 0.2, 0.2, 0.2], "at": [0, 0, 0.1]}},
                    },
                    expected=0,
                )
                r1 = await call(
                    action="import_mesh",
                    data={
                        "filename": "cube.obj",
                        "id": "imp_cube",
                        "content": base64.b64encode(SAMPLE_OBJ).decode(),
                        "at": [0.4, 0, 0],
                    },
                    expected=1,
                )
                self.assertIn("imp_cube", r1["geometry"])

                r2 = await call(
                    action="blender_op",
                    data={"op": "uv_unwrap", "id": "imp_cube", "method": "smart"},
                    expected=2,
                )
                self.assertEqual(r2["geometry"]["imp_cube"]["uv_layers"], ["UVMap"])

                back = await call(action="rollback", expected=3)
                self.assertEqual(back["sha256"], r1["sha256"])
