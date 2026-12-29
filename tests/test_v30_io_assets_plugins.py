"""Unit and integration tests for Release 3.0.0:
- Section 23 (23.01-23.26): Multi-format Data Exchange & round-trip fidelity
- Section 24 (24.01-24.14): Asset Management
- Section 26 (26.01-26.14): Plugin API
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import agent3d
from agent3d import Scene, run_code_snippet
from agent3d.api_registry import API_VERSION
from agent3d.asset_manager import normalize_mesh
from agent3d.bmesh import BMesh
from agent3d.errors import Agent3DError
from agent3d.io_exchange import (
    ExchangeAnimChannel,
    ExchangeAnimation,
    ExchangeBone,
    ExchangeCamera,
    ExchangeCurve,
    ExchangeInstance,
    ExchangeLight,
    ExchangeMaterial,
    ExchangeMesh,
    ExchangeMorphTarget,
    ExchangePointCloud,
    ExchangeScene,
    ExchangeSkin,
    ExchangeTexture,
    ExchangeVolume,
    export_scene,
    import_scene,
)
from agent3d.modifier_stack import apply_single_modifier
from agent3d.openvdb_native import is_available as openvdb_available
from agent3d.plugins import (
    DEFAULT_REGISTRY,
    PluginManifest,
    PluginRegistry,
    check_version_constraint,
)
from agent3d.rigging_motion import Action, Armature


def _make_png_bytes(color: tuple[int, int, int] = (200, 120, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_rich_exchange_scene() -> ExchangeScene:
    bm = BMesh.create_cube(size=(2.0, 1.0, 1.5), center=(0.0, 0.0, 0.75), name="hero_box")
    n_verts = len(bm.verts)
    ex = ExchangeScene(name="RichTest", extras={"author": "agent3d_test", "unit": "m"})
    ex.textures["wood_tex"] = ExchangeTexture(name="wood_tex", png_bytes=_make_png_bytes())
    ex.materials["wood"] = ExchangeMaterial(
        name="wood",
        base_color=(0.6, 0.4, 0.2, 1.0),
        metallic=0.1,
        roughness=0.45,
        emissive=(0.0, 0.0, 0.0),
        ior=1.52,
        transmission=0.05,
        base_color_texture="wood_tex",
        extras={"category": "timber"},
    )
    uv0 = [[i / max(1, n_verts - 1), 0.5] for i in range(n_verts)]
    uv1 = [[0.25, i / max(1, n_verts - 1)] for i in range(n_verts)]
    morph_deltas = [[0.0, 0.0, 0.25] for _ in range(n_verts)]
    joints = [[0, 1, 0, 0] for _ in range(n_verts)]
    weights = [[0.7, 0.3, 0.0, 0.0] for _ in range(n_verts)]
    ex.meshes["hero_mesh"] = ExchangeMesh(
        name="hero_mesh",
        bmesh=bm,
        material="wood",
        uv_channels={0: uv0, 1: uv1},
        vertex_colors=[[1.0, 0.5, 0.25, 1.0] for _ in range(n_verts)],
        morph_targets=[ExchangeMorphTarget(name="tall", deltas=morph_deltas)],
        morph_weights=[0.5],
        joints=joints,
        weights=weights,
        custom_attributes={"wear": [0.1 * i for i in range(n_verts)]},
        extras={"lod_level": 0},
    )
    ex.cameras["main_cam"] = ExchangeCamera(name="main_cam", fov_deg=50.0, near=0.1, far=500.0)
    ex.lights["sun"] = ExchangeLight(name="sun", kind="directional", color=(1.0, 0.95, 0.9), intensity=4.5)
    ex.bones["root_bone"] = ExchangeBone(name="root_bone", head=(0.0, 0.0, 0.0), tail=(0.0, 0.0, 0.5))
    ex.bones["tip_bone"] = ExchangeBone(name="tip_bone", parent="root_bone", head=(0.0, 0.0, 0.5), tail=(0.0, 0.0, 1.0))
    eye_mat = np.eye(4, dtype=np.float32).reshape(-1).tolist()
    ex.skins["hero_skin"] = ExchangeSkin(name="hero_skin", joints=["root_bone", "tip_bone"], inverse_bind_matrices=[eye_mat, eye_mat])
    ex.add_node("group_root", translation=(1.0, 2.0, 3.0))
    ex.add_node(
        "hero",
        parent="group_root",
        translation=(0.5, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
        mesh_name="hero_mesh",
        skin_name="hero_skin",
        instances=[
            ExchangeInstance(translation=(0.0, 0.0, 0.0)),
            ExchangeInstance(translation=(3.0, 0.0, 0.0)),
            ExchangeInstance(translation=(6.0, 0.0, 0.0)),
        ],
        extras={"room": "living"},
    )
    ex.add_node("cam_node", parent="group_root", camera_name="main_cam", translation=(4.0, -4.0, 3.0))
    ex.add_node("sun_node", light_name="sun", translation=(0.0, 0.0, 10.0))
    ex.animations.append(
        ExchangeAnimation(
            name="slide",
            channels=[
                ExchangeAnimChannel(
                    target_node="hero",
                    path="translation",
                    times=[0.0, 1.0],
                    values=[[0.5, 0.0, 0.0], [2.5, 0.0, 0.0]],
                )
            ],
        )
    )
    ex.curves["outline"] = ExchangeCurve(name="outline", points=[(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (0.0, 1.0, 0.0)], closed=True)
    ex.point_clouds["scan"] = ExchangePointCloud(
        name="scan",
        points=[(0.0, 0.0, 0.0), (1.25, 2.5, 3.75), (-1.0, 0.5, 2.0)],
        colors=[(255, 0, 0), (0, 255, 0), (0, 0, 255)],
        intensities=[100, 200, 300],
        classifications=[2, 6, 1],
    )
    ex.volumes["density"] = ExchangeVolume(
        name="density",
        voxels={(0, 0, 0): 0.8, (1, 0, 0): 0.5, (0, 1, 1): 1.0},
        origin=(0.0, 0.0, 0.0),
        voxel_size=0.25,
    )
    return ex


class TestV30IOExchange(unittest.TestCase):
    def test_gltf_glb_full_11_property_round_trip(self):
        ex = _make_rich_exchange_scene()
        with tempfile.TemporaryDirectory() as td:
            for fname in ("scene.glb", "scene.gltf"):
                p = Path(td) / fname
                res = export_scene(ex, p)
                self.assertTrue(p.is_file())
                self.assertGreater(res["size_bytes"], 100)
                rt = import_scene(p)
                # 23.16 Hierarchy
                self.assertEqual(rt.nodes["hero"].parent, "group_root")
                self.assertAlmostEqual(rt.nodes["group_root"].translation[2], 3.0, places=4)
                # 23.17 Materials
                self.assertIn("wood", rt.materials)
                self.assertAlmostEqual(rt.materials["wood"].metallic, 0.1, places=4)
                self.assertAlmostEqual(rt.materials["wood"].ior, 1.52, places=3)
                # 23.18 Textures
                self.assertIn("wood_tex", rt.textures)
                self.assertEqual(rt.textures["wood_tex"].png_bytes, ex.textures["wood_tex"].png_bytes)
                # 23.19 Multi-UV
                m = rt.meshes["hero_mesh"]
                self.assertIn(0, m.uv_channels)
                self.assertIn(1, m.uv_channels)
                self.assertEqual(len(m.uv_channels[0]), len(m.bmesh.verts))
                # 23.20 Animations
                self.assertEqual(len(rt.animations), 1)
                self.assertAlmostEqual(rt.animations[0].channels[0].values[-1][0], 2.5, places=4)
                # 23.21 Skeletons / Skins
                self.assertIn("hero_skin", rt.skins)
                self.assertEqual(rt.skins["hero_skin"].joints, ["root_bone", "tip_bone"])
                self.assertIsNotNone(m.joints)
                self.assertIsNotNone(m.weights)
                # 23.22 Morph Targets
                self.assertEqual(len(m.morph_targets), 1)
                self.assertEqual(m.morph_targets[0].name, "tall")
                self.assertAlmostEqual(m.morph_targets[0].deltas[0][2], 0.25, places=4)
                # 23.23 Instances
                self.assertEqual(len(rt.nodes["hero"].instances), 3)
                self.assertAlmostEqual(rt.nodes["hero"].instances[2].translation[0], 6.0, places=4)
                # 23.24 Cameras
                self.assertIn("main_cam", rt.cameras)
                self.assertAlmostEqual(rt.cameras["main_cam"].fov_deg, 50.0, places=3)
                # 23.25 Lights
                self.assertIn("sun", rt.lights)
                self.assertEqual(rt.lights["sun"].kind, "directional")
                self.assertAlmostEqual(rt.lights["sun"].intensity, 4.5, places=3)
                # 23.26 Custom attributes
                self.assertEqual(rt.extras.get("author"), "agent3d_test")
                self.assertEqual(rt.nodes["hero"].extras.get("room"), "living")
                self.assertIn("wear", m.custom_attributes)
                self.assertAlmostEqual(m.custom_attributes["wear"][1], 0.1, places=4)

    def test_all_other_14_formats_round_trip(self):
        ex = _make_rich_exchange_scene()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 23.02 OBJ + MTL
            p_obj = d / "model.obj"
            export_scene(ex, p_obj)
            self.assertTrue(p_obj.with_suffix(".mtl").is_file())
            rt_obj = import_scene(p_obj)
            self.assertIn("hero_mesh", rt_obj.meshes)
            self.assertIn("wood", rt_obj.materials)

            # 23.03 FBX 7.4 ASCII
            p_fbx = d / "model.fbx"
            export_scene(ex, p_fbx)
            rt_fbx = import_scene(p_fbx)
            self.assertIn("hero_mesh", rt_fbx.meshes)
            self.assertIn("wood", rt_fbx.materials)
            self.assertEqual(rt_fbx.nodes["hero"].parent, "group_root")

            # 23.04 USD / USDA / USDC
            for ext in (".usd", ".usda", ".usdc"):
                pu = d / f"scene{ext}"
                export_scene(ex, pu)
                if ext == ".usdc":
                    self.assertTrue(pu.read_bytes().startswith(b"PXR-USDC"))
                rtu = import_scene(pu)
                self.assertIn("hero", rtu.meshes)
                self.assertIn("wood", rtu.materials)

            # 23.05 USDZ (ZIP_STORED)
            p_usdz = d / "scene.usdz"
            export_scene(ex, p_usdz)
            with zipfile.ZipFile(p_usdz, "r") as zf:
                self.assertEqual(zf.namelist()[0], "scene.usda")
                self.assertEqual(zf.getinfo("scene.usda").compress_type, zipfile.ZIP_STORED)
            rt_usdz = import_scene(p_usdz)
            self.assertIn("hero", rt_usdz.meshes)
            self.assertIn("wood_tex", rt_usdz.textures)

            # 23.06 Alembic (.abc)
            p_abc = d / "anim.abc"
            export_scene(ex, p_abc)
            self.assertTrue(p_abc.read_bytes().startswith(b"Ogawa"))
            rt_abc = import_scene(p_abc)
            self.assertIn("hero_mesh", rt_abc.meshes)
            self.assertEqual(len(rt_abc.animations), 1)

            # 23.07 PLY (binary & ASCII)
            for bin_flag, name in ((True, "bin.ply"), (False, "asc.ply")):
                pp = d / name
                export_scene(ex, pp, binary=bin_flag)
                rtp = import_scene(pp)
                self.assertGreater(len(rtp.get_primary_mesh().bmesh.verts), 0)

            # 23.08 SVG
            p_svg = d / "vec.svg"
            export_scene(ex, p_svg)
            rt_svg = import_scene(p_svg)
            self.assertIn("outline", rt_svg.curves)
            self.assertEqual(len(rt_svg.curves["outline"].points), 4)

            # 23.09 BVH
            arm = Armature("biped")
            arm.add_bone("hips", (0.0, 0.0, 1.0), (0.0, 0.0, 1.2))
            arm.add_bone("spine", (0.0, 0.0, 1.2), (0.0, 0.0, 1.6), parent="hips")
            arm.rebuild_rest_pose()
            act = Action("walk")
            act.keyframe("pose.bones['hips'].location[2]", 0, 0.0)
            act.keyframe("pose.bones['hips'].location[2]", 10, 0.1)
            ex_bvh = ExchangeScene(name="mocap", armature_obj=arm, action_obj=act)
            p_bvh = d / "walk.bvh"
            export_scene(ex_bvh, p_bvh)
            rt_bvh = import_scene(p_bvh)
            self.assertIn("hips", rt_bvh.bones)
            self.assertIn("spine", rt_bvh.bones)

            # 23.10 OpenVDB (native libopenvdb)
            if openvdb_available():
                p_vdb = d / "smoke.vdb"
                export_scene(ex, p_vdb)
                self.assertTrue(p_vdb.read_bytes().startswith(b" BDV\x00\x00\x00\x00"))
                rt_vdb = import_scene(p_vdb)
                self.assertIn("density", rt_vdb.volumes)
                self.assertAlmostEqual(rt_vdb.volumes["density"].voxels[(0, 0, 0)], 0.8, places=4)

            # 23.11 STL (binary & ASCII)
            for bin_flag, name in ((True, "bin.stl"), (False, "asc.stl")):
                ps = d / name
                export_scene(ex, ps, binary=bin_flag)
                rts = import_scene(ps)
                self.assertGreater(len(rts.get_primary_mesh().bmesh.faces), 0)

            # 23.12 3MF
            p_3mf = d / "print.3mf"
            export_scene(ex, p_3mf)
            rt_3mf = import_scene(p_3mf)
            self.assertIn("hero_mesh", rt_3mf.meshes)
            self.assertIn("wood", rt_3mf.materials)

            # 23.13 DXF
            p_dxf = d / "plan.dxf"
            export_scene(ex, p_dxf)
            rt_dxf = import_scene(p_dxf)
            self.assertIn("hero_mesh", rt_dxf.meshes)
            self.assertIn("outline", rt_dxf.curves)

            # 23.14 STEP & IGES
            p_step = d / "part.step"
            export_scene(ex, p_step)
            self.assertIn("ISO-10303-21;", p_step.read_text())
            rt_step = import_scene(p_step)
            self.assertGreater(len(rt_step.get_primary_mesh().bmesh.faces), 0)

            p_igs = d / "part.igs"
            export_scene(ex, p_igs)
            rt_igs = import_scene(p_igs)
            self.assertGreater(len(rt_igs.get_primary_mesh().bmesh.faces), 0)

            # 23.15 LAS & LAZ
            for ext in (".las", ".laz"):
                pl = d / f"lidar{ext}"
                export_scene(ex, pl)
                self.assertTrue(pl.read_bytes().startswith(b"LASF"))
                rtl = import_scene(pl)
                pc = rtl.point_clouds["lidar"]
                self.assertEqual(len(pc.points), 3)
                self.assertAlmostEqual(pc.points[1][2], 3.75, places=2)
                self.assertEqual(pc.classifications, [2, 6, 1])


class TestV30AssetManager(unittest.TestCase):
    def test_asset_lifecycle_search_versioning_links_overrides_package_dedup_lods(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj_a = root / "proj_a"
            proj_b = root / "proj_b"
            ext_lib = root / "ext_models"
            proj_a.mkdir()
            proj_b.mkdir()
            ext_lib.mkdir()

            # Write a model into external directory for 24.02 indexing
            cube_bm = BMesh.create_cube(size=(100.0, 100.0, 180.0), name="dining_chair")
            export_scene(cube_bm, ext_lib / "oak_dining_chair.obj")

            with Scene(proj_a) as sa, Scene(proj_b) as sb:
                # 24.01 & 24.02
                sa.assets.add_library("furniture", ext_lib)
                self.assertIn("furniture", sa.assets.list_libraries())
                indexed = sa.assets.index_directory(ext_lib, library="furniture", tags=["modern", "furniture"], generate_previews=True)
                self.assertEqual(len(indexed), 1)
                self.assertTrue(Path(indexed[0].preview_path).is_file())

                # 24.03 Semantic search snippet from checklist
                found = sa.assets.search("modern wooden dining chair", max_triangles=20000, rigged=False)
                self.assertEqual(len(found), 1)
                chair = sa.assets.instantiate(found[0], name="chair_1", normalize=True, source_units="cm", target_height=0.9, origin="bottom_center")
                self.assertAlmostEqual(max(v.co[2] for v in chair.data.bmesh.verts), 0.9, places=3)
                self.assertAlmostEqual(min(v.co[2] for v in chair.data.bmesh.verts), 0.0, places=3)

                # 24.05 Metadata & tags
                sa.assets.set_metadata(found[0].asset_id, tags=["oak", "modern", "seating"], metadata={"designer": "A3D"})
                self.assertEqual(sa.assets.get(found[0].asset_id).metadata["designer"], "A3D")

                # 24.06 Versioning
                v1_bm = BMesh.create_cube(size=(1.0, 1.0, 1.0), name="crate")
                rec1 = sa.assets.publish_asset("crate", v1_bm, tags=["prop"])
                self.assertEqual(rec1.version, 1)

                # 24.07 Link & 24.08 Overrides
                lnk = sa.assets.link_asset(rec1.asset_id, object_name="crate_linked", overrides={"location": (5.0, 0.0, 0.0)})
                sa.assets.set_override(lnk["link_id"], "scale", (2.0, 2.0, 2.0))

                # Publish v2 & 24.09 update dependent scenes preserving override
                v2_bm = BMesh.create_cube(size=(1.5, 1.5, 1.5), name="crate")
                rec2 = sa.assets.publish_asset("crate", v2_bm, tags=["prop"])
                self.assertEqual(rec2.version, 2)
                self.assertEqual(len(sa.assets.list_versions("crate")), 2)
                upd = sa.assets.update_dependent_scenes("crate", scenes=[sb])
                self.assertEqual(upd["updated_links"], 1)
                linked_obj = sa.data_model.objects["crate_linked"]
                self.assertEqual(linked_obj.custom_properties["asset_version"], 2)
                self.assertAlmostEqual(linked_obj.location[0], 5.0, places=4)
                self.assertAlmostEqual(linked_obj.scale[0], 2.0, places=4)

                # 24.13 Automatic LODs
                lods = sa.assets.generate_lods("crate", ratios=(0.5, 0.25))
                self.assertEqual(len(lods), 2)
                for l in lods:
                    self.assertTrue(Path(l["path"]).is_file())

                # 24.11 Deduplication
                dup_a = BMesh.create_cube(size=(1.0, 1.0, 1.0), name="d1")
                dup_b = BMesh.create_cube(size=(1.0, 1.0, 1.0), name="d2")
                sa.data_model.meshes.add(type(chair.data)("d1_m", bmesh=dup_a))
                sa.data_model.meshes.add(type(chair.data)("d2_m", bmesh=dup_b))
                sa.data_model.objects.new("d1_obj", data_name="d1_m", data_type="mesh")
                sa.data_model.objects.new("d2_obj", data_name="d2_m", data_type="mesh")
                dedup = sa.assets.deduplicate_project()
                self.assertGreaterEqual(dedup["rebound_objects"], 1)

                # 24.10 Packaging ZIP
                pkg = sa.assets.package_project(root / "bundle.zip")
                self.assertTrue(Path(pkg["package"]).is_file())
                with zipfile.ZipFile(pkg["package"], "r") as zf:
                    self.assertIn("manifest.json", zf.namelist())

                # 24.12 Missing dependency resolution
                relocated = root / "relocated"
                relocated.mkdir()
                orig = Path(ext_lib / "oak_dining_chair.obj")
                moved = relocated / orig.name
                moved.write_bytes(orig.read_bytes())
                orig.unlink()
                res_dep = sa.assets.resolve_missing_dependencies([relocated])
                self.assertEqual(len(res_dep["resolved"]), 1)
                self.assertEqual(Path(sa.assets.get(found[0].asset_id).path), moved.resolve())

                # 24.14 Normalization Y-up
                y_bm = BMesh.create_cube(size=(1.0, 4.0, 2.0), name="ybox")
                z_bm = normalize_mesh(y_bm, up_axis="Y", origin="bottom_center")
                z_span = max(v.co[2] for v in z_bm.verts) - min(v.co[2] for v in z_bm.verts)
                self.assertAlmostEqual(z_span, 4.0, places=4)


class TestV30PluginAPI(unittest.TestCase):
    def test_all_decorators_mcp_registration_hooks_and_dependencies(self):
        reg = PluginRegistry()
        self.assertTrue(check_version_constraint("1.4.2", "^1.2.0"))
        self.assertFalse(check_version_constraint("2.0.0", "^1.2.0"))
        self.assertTrue(check_version_constraint("1.2.5", "~1.2.0"))

        reg.register_plugin(PluginManifest(name="core_ext", version="1.2.0"))
        reg.register_plugin(PluginManifest(name="arch_ext", version="0.5.0", dependencies={"core_ext": ">=1.0.0"}))
        order = reg.validate_dependencies()
        self.assertLess(order.index("core_ext"), order.index("arch_ext"))

        # Cycle detection
        reg.register_plugin(PluginManifest(name="cyc_a", version="1.0.0", dependencies={"cyc_b": "*"}))
        reg.register_plugin(PluginManifest(name="cyc_b", version="1.0.0", dependencies={"cyc_a": "*"}))
        with self.assertRaises(Agent3DError) as ctx:
            reg.validate_dependencies()
        self.assertEqual(ctx.exception.code, "E_CYCLE_DETECTED")
        reg.unregister_plugin("cyc_a")
        reg.unregister_plugin("cyc_b")

        events: list[str] = []

        @agent3d.operation("say_hi", plugin="core_ext", expose_mcp=True, registry=reg)
        def say_hi(who: str) -> str:
            return f"hi {who}"

        @agent3d.geometry_generator("hex_plate", plugin="core_ext", registry=reg)
        def hex_plate(r: float = 1.0):
            return BMesh.create_cube(size=(r, r, 0.1))

        @agent3d.modifier("architectural_windows", plugin="arch_ext", registry=DEFAULT_REGISTRY)
        def architectural_windows(mesh, rows=1, columns=1, depth=0.1):
            for v in mesh.verts:
                v.co[2] += float(depth) * rows * columns
            return mesh

        @agent3d.geo_node("custom_gn", plugin="core_ext", registry=reg)
        def custom_gn(x):
            return x

        @agent3d.shader_node("custom_sn", plugin="core_ext", registry=reg)
        def custom_sn(x):
            return x

        @agent3d.importer(".dummy", plugin="core_ext", registry=reg)
        def imp_dummy(path):
            return ExchangeScene(name=path.stem)

        @agent3d.exporter(".dummy", plugin="core_ext", registry=reg)
        def exp_dummy(scene, path):
            path.write_text("DUMMY", encoding="utf-8")
            return {"ok": True}

        @agent3d.physics_solver("verlet_custom", plugin="core_ext", registry=reg)
        def custom_solver(state):
            return state

        @agent3d.validator("non_empty", plugin="core_ext", registry=reg)
        def custom_val(scene):
            return True

        @agent3d.render_pass("custom_aov", plugin="core_ext", registry=reg)
        def custom_pass(buf):
            return buf

        @agent3d.event_handler("asset_loaded", plugin="core_ext", registry=reg)
        def on_loaded(payload):
            events.append(f"event:{payload}")

        @agent3d.before_eval(plugin="core_ext", registry=DEFAULT_REGISTRY)
        def hook_be(ctx):
            events.append("before_eval")

        @agent3d.after_eval(plugin="core_ext", registry=DEFAULT_REGISTRY)
        def hook_ae(ctx):
            events.append("after_eval")

        try:
            self.assertEqual(reg.call_operation("say_hi", "agent"), "hi agent")
            # 26.13 auto-registered into MCP api_registry
            with tempfile.TemporaryDirectory() as td:
                sc = Scene(td)
                self.assertEqual(sc.api_version, API_VERSION)
                sch = sc.schema("plugin.operation.say_hi")
                self.assertEqual(sch["title"], "plugin.operation.say_hi")
                self.assertIn("scene.export_file", sc.schema()["operations"])

                # 26.03 modifier_stack dispatches plugin modifier
                bm = BMesh.create_cube(size=(1.0, 1.0, 1.0))
                z0 = float(bm.verts[0].co[2])
                res_bm = apply_single_modifier(bm, {"type": "architectural_windows", "rows": 2, "columns": 2, "depth": 0.25})
                self.assertAlmostEqual(float(res_bm.verts[0].co[2]), z0 + 1.0, places=5)

                # 26.06 custom exporter/importer dispatch
                dp = Path(td) / "test.dummy"
                export_scene(sc.data_model, dp, registry=reg)
                self.assertEqual(dp.read_text(), "DUMMY")
                ex_in = import_scene(dp, registry=reg)
                self.assertEqual(ex_in.name, "test")

                # 26.10 event & 26.11 eval hooks
                reg.fire_event("asset_loaded", "chair")
                sc.evaluate()
                self.assertIn("event:chair", events)
                self.assertIn("before_eval", events)
                self.assertIn("after_eval", events)

                # Transaction & Code Mode access
                with sc.transaction(name="io_tx", dry_run=True) as tx:
                    self.assertIs(tx.assets, sc.assets)
                cm = run_code_snippet(td, "result = scene.plugins()")
                self.assertIn("architectural_windows", cm["result"]["modifiers"])
        finally:
            reg.unregister_plugin("core_ext")
            DEFAULT_REGISTRY.unregister("modifier", "architectural_windows")
            DEFAULT_REGISTRY.unregister_plugin("core_ext")
            self.assertNotIn("plugin.operation.say_hi", agent3d.api_registry.OPERATIONS)


if __name__ == "__main__":
    unittest.main()
