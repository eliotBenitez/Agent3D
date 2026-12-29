"""Comprehensive unit and MCP integration tests for Agent3D v2.7:
- Section 12 (12.01 - 12.38): Runtime Shader Nodes, BSDF closures, Mix/Add,
  Light Path/Falloff, procedural textures, Shader Node Groups, displacement,
  runtime bump, parallax mapping, and mip derivative filtering.
- Section 14 (14.01 - 14.30): Importance sampling, MIS, Light/Shadow linking,
  Light Groups, Ray Visibility, Portals, IES profiles, Multilayer BSDF,
  Nested Dielectrics, Adaptive Sampling, Progressive checkpoint resume,
  Out-of-core LRU cache, Multi-Level TLAS, Multi-GPU/Distributed tiling,
  RenderControl, Profiler, Motion Blur, VDBGrid & volume marching, Curve
  intersection, Multi-sample Cryptomatte, AOV/ViewLayer, Shadow Catcher, Deep.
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
from agent3d.path_tracer_v2 import (
    AdaptiveSampler,
    CurveRayIntersector,
    CustomAOVRegistry,
    DeepImageBuffer,
    DeformationMotionBlur,
    DistributedRenderCoordinator,
    IESProfile,
    LightGroupBuffers,
    LightLinkingTable,
    LightPortal,
    MaterialPathFilter,
    MultiGPUScheduler,
    MultilayerBSDF,
    MultiLevelTLAS,
    MultiSampleCryptomatte,
    NestedDielectricStack,
    OutOfCoreCache,
    ProgressiveRenderState,
    RayVisibility,
    RenderControl,
    RenderProfiler,
    ShadowCatcherPass,
    VDBGrid,
    ViewLayer,
    importance_sample_bsdf,
    march_heterogeneous_volume,
    mis_weight,
)
from agent3d.sdk import Scene
from agent3d.shader_runtime import (
    HitContext,
    RuntimeShaderGraph,
    ShaderNodeGroup,
    add_shader,
    apply_adaptive_microdisplacement,
    apply_true_displacement,
    apply_vector_displacement,
    background,
    diffuse_bsdf,
    glass_bsdf,
    glossy_bsdf,
    hair_bsdf,
    holdout,
    light_falloff,
    light_path,
    mix_shader,
    parallax_mapping,
    principled_volume,
    refraction_bsdf,
    runtime_ao,
    runtime_bump,
    sample_filtered_texture,
    tex_animated,
    tex_brick,
    tex_environment,
    tex_gabor,
    tex_image_sequence,
    tex_magic,
    tex_noise,
    tex_noise_4d,
    tex_sky,
    tex_udim,
    tex_voronoi,
    tex_white_noise,
    translucent_bsdf,
    transparent_bsdf,
    volume_scatter,
)


class TestV27RuntimeShaders(unittest.TestCase):
    def test_closures_mix_add_light_path_falloff_and_groups(self):
        # 12.01 - 12.17, 12.32
        ctx = HitContext(position=np.array([0.2, 0.3, 0.4]), uv=(0.3, 0.6), pointiness=0.7, attributes={"wear": 0.8})
        wo = np.array([0.0, 0.0, 1.0])
        wi = np.array([0.3, 0.2, 0.9])
        nrm = np.array([0.0, 0.0, 1.0])

        for ct in (
            diffuse_bsdf([0.8, 0.4, 0.2]),
            glossy_bsdf([1.0, 0.9, 0.8], roughness=0.2),
            glass_bsdf([1.0, 1.0, 1.0], ior=1.5),
            refraction_bsdf([0.9, 1.0, 0.95], ior=1.33),
            transparent_bsdf([1.0, 1.0, 1.0]),
            translucent_bsdf([0.9, 0.5, 0.3]),
            hair_bsdf([0.3, 0.2, 0.1]),
            principled_volume([0.8, 0.8, 0.8], density=1.2, g=0.3),
            volume_scatter([0.7, 0.7, 0.8], density=0.8),
            holdout(),
            background([0.2, 0.4, 0.9], strength=2.0),
        ):
            val = ct.eval_brdf(wo, wi, nrm)
            self.assertTrue(np.all(np.isfinite(val)))

        mixed = mix_shader(diffuse_bsdf([1, 0, 0]), glossy_bsdf([1, 1, 1]), 0.4)
        self.assertEqual(len(mixed.closures), 2)
        added = add_shader(diffuse_bsdf([0.5, 0.5, 0.5]), glossy_bsdf([0.2, 0.2, 0.2]))
        self.assertEqual(len(added.closures), 2)

        lp = light_path(ctx)
        self.assertEqual(lp["is_camera_ray"], 1.0)
        self.assertAlmostEqual(light_falloff(100.0, 2.0, mode="quadratic"), 25.0)
        self.assertAlmostEqual(light_falloff(100.0, 2.0, mode="linear"), 50.0)
        self.assertAlmostEqual(light_falloff(100.0, 2.0, mode="constant"), 100.0)

        grp = ShaderNodeGroup(
            "coated",
            inputs=[{"name": "base_col", "default": [0.8, 0.2, 0.1]}],
            outputs=[{"name": "shader"}],
            nodes={
                "c": {"type": "group_input", "name": "base_col", "default": [0.8, 0.2, 0.1]},
                "d": {"type": "diffuse_bsdf", "color": "@c"},
                "g": {"type": "glossy_bsdf", "roughness": 0.1},
                "m": {"type": "mix_shader", "a": "@d", "b": "@g", "factor": 0.25},
            },
            output_node="m",
        )
        sg = RuntimeShaderGraph("car_paint", node_groups={"coated": grp})
        sg.add_node("use_grp", "group", group="coated", base_col=[0.1, 0.3, 0.9])
        sg.set_output("use_grp")
        tree = sg.evaluate(ctx)
        self.assertEqual(len(tree.closures), 2)
        self.assertAlmostEqual(runtime_ao(ctx), 0.8, places=4)

    def test_textures_displacement_bump_parallax_and_filtering(self):
        # 12.18 - 12.31, 12.33 - 12.38
        self.assertIn("fac", tex_brick((0.2, 0.3)))
        self.assertEqual(tex_magic([0.1, 0.2, 0.3]).shape, (3,))
        self.assertTrue(0.0 <= tex_white_noise([1.2, 3.4, 5.6]) <= 1.0)
        self.assertTrue(0.0 <= tex_gabor([0.1, 0.2, 0.0]) <= 1.0)
        for mode in ("fbm", "multifractal", "ridged"):
            self.assertTrue(0.0 <= tex_noise([0.5, 0.2, 0.1], mode=mode) <= 1.0)
        for feat in ("f1", "f2", "smooth_f1", "distance_to_edge"):
            self.assertGreaterEqual(tex_voronoi([0.3, 0.4, 0.5], feature=feat), 0.0)
        self.assertTrue(0.0 <= tex_noise_4d([0.1, 0.2, 0.3], w=0.5) <= 1.0)
        env = np.full((16, 32, 3), 0.5, dtype=np.float32)
        self.assertEqual(tex_environment([0, 0, 1], env).shape, (3,))
        self.assertEqual(tex_sky([0, 0, 1]).shape, (3,))
        self.assertAlmostEqual(tex_animated(lambda p, t: float(p[0]) + t, [1, 0, 0], 2.5), 3.5)
        seq = [np.full((8, 8, 3), float(i)) for i in range(3)]
        self.assertAlmostEqual(float(tex_image_sequence(seq, 2, (0.5, 0.5))[0]), 2.0)
        tiles = {1001: np.full((8, 8, 3), 0.2), 1002: np.full((8, 8, 3), 0.9)}
        self.assertAlmostEqual(float(tex_udim((1.5, 0.5), tiles)[0]), 0.9)

        # Displacement, bump, parallax, mip filtering
        bm = BMesh.create_cube((2.0, 2.0, 2.0))
        d1 = apply_true_displacement(bm, lambda p: float(np.sin(p[0])), scale=0.1)
        d2 = apply_vector_displacement(bm, lambda p: [0.1, 0.0, 0.2], scale=0.5)
        d3 = apply_adaptive_microdisplacement(bm, lambda p: 0.2, camera_pos=[0, -2, 0], max_edge_len=0.5, scale=0.1)
        self.assertTrue(d1.validate_topology()["ok"] and d2.validate_topology()["ok"])
        self.assertGreater(len(d3.verts), len(bm.verts))

        bn = runtime_bump([0, 0, 1], [1, 0, 0], [0, 1, 0], lambda uv: float(np.sin(uv[0] * 10.0)), (0.2, 0.3))
        self.assertAlmostEqual(float(np.linalg.norm(bn)), 1.0, places=5)
        puv = parallax_mapping((0.5, 0.5), [0.3, 0.2, 0.9], lambda uv: 0.3, scale=0.05)
        self.assertNotEqual(puv, (0.5, 0.5))
        rgb, mip = sample_filtered_texture(np.ones((64, 64, 3)), (0.25, 0.25), dudx=0.05, dvdy=0.05)
        self.assertGreater(mip, 0.0)
        self.assertTrue(np.allclose(rgb, [1.0, 1.0, 1.0]))


class TestV27PathTracerV2(unittest.TestCase):
    def test_transport_scheduling_volumes_curves_and_passes(self):
        # 14.01 - 14.30
        c = glossy_bsdf([1, 1, 1], roughness=0.2).closures[0]
        wi, pdf, w = importance_sample_bsdf(c, [0, 0, 1], [0, 0, 1], 0.3, 0.7)
        self.assertGreater(pdf, 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(wi)), 1.0, places=5)
        self.assertAlmostEqual(mis_weight(1.0, 1.0, heuristic="power"), 0.5)
        self.assertAlmostEqual(mis_weight(3.0, 1.0, heuristic="balance"), 0.75)

        ll = LightLinkingTable()
        ll.link("key", "hero", include=True)
        ll.exclude_shadow("key", "glass")
        self.assertTrue(ll.affects_object("key", "hero"))
        self.assertFalse(ll.affects_object("key", "bg"))
        self.assertFalse(ll.casts_shadow("key", "glass"))

        lg = LightGroupBuffers(4, 4)
        lg.add("sun", np.ones((4, 4, 3)) * 2.0)
        lg.add("rim", np.ones((4, 4, 3)) * 1.0)
        self.assertAlmostEqual(float(lg.combine({"sun": 0.5, "rim": 2.0})[0, 0, 0]), 3.0)

        self.assertFalse(RayVisibility(shadow=False).visible_to("shadow"))
        portal = LightPortal([0, 0, 2], [0, 0, -1], 2.0, 1.0)
        self.assertEqual(portal.sample_point(0.5, 0.5).tolist(), [0.0, 0.0, 2.0])

        ies_txt = "IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 3 1 1 2 0.1 0.1 0.0\n1 1 10\n0 45 90\n0\n100 50 0\n"
        ies = IESProfile.from_ies_text(ies_txt)
        self.assertAlmostEqual(ies.evaluate(22.5, 0.0), 75.0, places=3)

        self.assertTrue(MaterialPathFilter(max_diffuse=3).allow_bounce("diffuse", 2))
        self.assertFalse(MaterialPathFilter(max_diffuse=3).allow_bounce("diffuse", 3))
        ml = MultilayerBSDF([glossy_bsdf([1, 1, 1]).closures[0], diffuse_bsdf([0.8, 0.2, 0.2]).closures[0]])
        self.assertTrue(np.all(np.isfinite(ml.eval_brdf([0, 0, 1], [0.2, 0, 0.9], [0, 0, 1]))))

        nd = NestedDielectricStack(1.0)
        self.assertEqual(nd.enter("glass", 1.5, priority=10), (1.0, 1.5))
        self.assertEqual(nd.enter("water", 1.33, priority=5), (1.5, 1.5))  # lower priority stays inside glass!
        self.assertEqual(nd.exit("glass"), (1.5, 1.33))

        # Adaptive sampler & Progressive checkpoint save/resume
        samp = AdaptiveSampler(4, 4, threshold=0.05, min_spp=4)
        for _ in range(5):
            active = samp.add_sample(np.full((4, 4), 0.5))
        self.assertFalse(np.any(active))

        with tempfile.TemporaryDirectory() as td:
            prog = ProgressiveRenderState(4, 4)
            prog.add_sample(np.full((4, 4, 3), 2.0))
            ckpt = prog.save_checkpoint(Path(td) / "prog.npz")
            prog2 = ProgressiveRenderState.load_checkpoint(ckpt)
            prog2.add_sample(np.full((4, 4, 3), 4.0))
            self.assertAlmostEqual(float(prog2.image()[0, 0, 0]), 3.0)

            # VDBGrid save/load & heterogeneous volume marching
            vdb = VDBGrid((0, 0, 0), voxel_size=0.5)
            vdb.set(0, 0, 0, 2.0)
            vdb.set(1, 0, 0, 2.0)
            vp = vdb.save(Path(td) / "smoke.vdb.json")
            vdb2 = VDBGrid.load(vp)
            march = march_heterogeneous_volume(vdb2, [-0.5, 0.25, 0.25], [1, 0, 0], 2.0, step_size=0.1)
            self.assertLess(march["transmittance"], 1.0)
            self.assertGreater(march["scattered"], 0.0)

        # Out-of-core LRU, TLAS, MultiGPU, Distributed, Control, Profiler
        cache = OutOfCoreCache(budget_bytes=100)
        cache.put("a", 1, 60)
        cache.put("b", 2, 60)
        self.assertEqual(cache.evictions, 1)
        self.assertIsNone(cache.get("a"))

        tlas = MultiLevelTLAS([{"min": [0, 0, 0], "max": [1, 1, 1]}, {"min": [2, 0, 0], "max": [3, 2, 2]}])
        self.assertEqual(tlas.root_bounds[1], [3.0, 2.0, 2.0])

        sched = MultiGPUScheduler(["gpu:0", "gpu:1"]).assign(128, 128, tile_size=64)
        self.assertEqual(len(sched["gpu:0"]), 2)
        coord = DistributedRenderCoordinator(["w0", "w1"])
        img = coord.render(64, 64, lambda w, t: np.full((t[3], t[2], 3), 1.0 if w == "w0" else 2.0), tile_size=32)
        self.assertEqual(img.shape, (64, 64, 3))

        ctrl = RenderControl()
        ctrl.pause()
        self.assertTrue(ctrl.paused)
        ctrl.resume()
        ctrl.cancel()
        self.assertTrue(ctrl.cancelled)

        prof = RenderProfiler()
        prof.record(material="gold", obj="orb", rays=100, ms=2.5)
        self.assertEqual(prof.report()["materials"]["gold"]["rays"], 100.0)

        # Motion Blur, Curve Ray Intersector, Cryptomatte, AOV, ViewLayer, Shadow Catcher, Deep
        mb = DeformationMotionBlur(np.zeros((2, 3)), np.ones((2, 3)))
        self.assertTrue(np.allclose(mb.at_time(0.5), 0.5))

        cri = CurveRayIntersector(np.array([[0, 0, 0]]), np.array([[0, 0, 2]]), np.array([0.1]))
        hit = cri.intersect([0, -2, 1], [0, 1, 0])
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit[1], 2.0, places=2)

        cm = MultiSampleCryptomatte(4, 4, rank=2)
        cm.add_sample(1, 1, 101, 0.3)
        cm.add_sample(1, 1, 202, 0.7)
        self.assertEqual(cm.get_pixel(1, 1)[0][0], 202)

        aov = CustomAOVRegistry(4, 4)
        aov.register("custom_mask", channels=1)
        aov.write("custom_mask", 0, 0, [1.0])
        vl = ViewLayer("main", include_collections=["chars"], holdout_collections=["matte"])
        self.assertEqual(vl.name, "main")

        sc_pass = ShadowCatcherPass.compute(np.full((2, 2, 3), 0.5), np.ones((2, 2, 3)))
        self.assertAlmostEqual(float(sc_pass[0, 0, 0]), 0.5)

        deep = DeepImageBuffer(2, 2)
        deep.add_sample(0, 0, 5.0, 0.0, 0.0, 1.0, 1.0)
        deep.add_sample(0, 0, 2.0, 1.0, 0.0, 0.0, 0.5)
        flat = deep.flatten()
        self.assertAlmostEqual(float(flat[0, 0, 0]), 0.5, places=4)
        self.assertAlmostEqual(float(flat[0, 0, 2]), 0.5, places=4)

    def test_mcp_codemode_v27(self):
        async def run():
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "mcp_v27"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", "agent3d.server", str(proj)],
                    env={k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ},
                )
                async with stdio_client(params) as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    code = """
sh = scene.runtime_shader("test")
sh.add_node("d", "diffuse_bsdf", color=[0.8, 0.3, 0.2])
sh.set_output("d")
vdb = scene.vdb_grid(voxel_size=0.5)
vdb.set(0, 0, 0, 1.5)
result = {"density": vdb.sample([0.1, 0.1, 0.1]), "api_version": scene.api_version}
"""
                    r = await client.call_tool("run_code", {"code": code})
                    self.assertFalse(r.is_error, r.content)
                    out = json.loads(r.content[0].text)
                    self.assertEqual(out["result"]["density"], 1.5)
                    from agent3d.api_registry import API_VERSION

                    self.assertEqual(out["result"]["api_version"], API_VERSION)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
