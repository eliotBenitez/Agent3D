"""Modifier, shader and unified transport contracts."""

import importlib.util
import shutil
import tempfile
import unittest
from ctypes.util import find_library
from pathlib import Path

from agent3d.glb_tools import read_accessor, read_glb
from agent3d.sdk import Scene

MODELING = all(
    importlib.util.find_spec(m)
    for m in (
        "trimesh",
        "xatlas",
        "skimage",
        "manifold3d",
        "meshoptimizer",
        "fcl",
        "OpenEXR",
        "embreex",
        "mmh3",
    )
)
GPU = (
    shutil.which("glslc")
    and find_library("vulkan")
    and find_library("embree4")
    and find_library("OpenImageDenoise")
)


def procedural():
    return {
        "resolution": 64,
        "nodes": {
            "grain": {"type": "noise", "scale": 5},
            "tint": {
                "type": "color_ramp",
                "factor": "grain",
                "stops": [[0, "#223344"], [1, "#eecbaa"]],
            },
            "b": {"type": "bump", "height": "grain"},
            "s": {
                "type": "principled",
                "color": "tint",
                "roughness": "grain",
                "bump": "b",
                "clearcoat": 0.7,
                "sheen": 0.3,
                "anisotropy": 0.6,
                "iridescence": 0.4,
            },
        },
        "output": "s",
    }


@unittest.skipUnless(MODELING, "Install modeling extra")
class Modeling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = Scene(self.root)
        self.addCleanup(self.scene.close)
        self.scene.apply(
            {
                "mode": "solid",
                "params": {"copies": 2},
                "objects": {
                    "body": {"shape": ["box", 1, 1, 1], "at": [0, 0, 0]},
                    "tool": {"shape": ["box", 0.2, 0.2, 2], "at": [0.2, 0, 0]},
                },
                "scene": {
                    "camera": {"at": [1, -4, 2], "look": [0, 0, 0], "fov": 38},
                    "world": {"strength": 1, "color": "#ccddee"},
                },
            }
        )

    def test_untextured_anisotropy_exports_orthogonal_tangents(self):
        import numpy as np

        result = self.scene.shader_nodes("body", {
            "nodes": {"brass": {"type": "principled", "metallic": 0.9, "anisotropy": 0.65}},
            "output": "brass",
        })
        model, raw = read_glb(self.root / result["file"])
        node = next(n for n in model["nodes"] if n.get("name") == "p_body")
        attrs = model["meshes"][node["mesh"]]["primitives"][0]["attributes"]
        self.assertNotIn("TEXCOORD_0", attrs)
        normals = np.asarray(read_accessor(model, raw, attrs["NORMAL"]))
        tangents = np.asarray(read_accessor(model, raw, attrs["TANGENT"]))
        np.testing.assert_allclose(np.linalg.norm(tangents[:, :3], axis=1), 1, atol=1e-6)
        np.testing.assert_allclose((normals * tangents[:, :3]).sum(axis=1), 0, atol=1e-6)
        np.testing.assert_array_equal(tangents[:, 3], 1)

    def test_revision_and_stack(self):
        first = self.scene.modifier("body", "round", type="bevel", width=0.08)
        self.assertFalse(first["geometry"]["body"]["open"])
        self.assertGreater(first["geometry"]["body"]["faces"], 12)
        s = self.scene.session()
        s.modifier("body", "copies", type="array", count="$copies", offset=[2, 0, 0])
        s.modifier("body", "round", enabled=False, index=1)
        s.set_params(copies=3)
        doc = s.doc
        self.assertEqual(doc["objects"]["body"]["shape"], ["box", 1, 1, 1])
        self.assertEqual(doc["modifiers"]["body"][0]["key"], "copies")
        self.assertEqual(s.commit()["geometry"]["body"]["components"], 3)
        s.modifier("body", "copies", remove=True)
        s.modifier("body", "round", remove=True)
        self.assertNotIn("modifiers", s.doc)
        self.assertEqual(s.commit()["geometry"]["body"]["faces"], 12)

    def test_dependency_and_atomic_errors(self):
        s = self.scene.session()
        s.modifier("body", "hole", type="boolean", target="tool", hide_target=True)
        before = s.generation
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            s.modifier("tool", "bad", type="boolean", target="body")
        graph = procedural()
        graph["nodes"]["grain"] = {"type": "math", "operation": "add", "a": "grain"}
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            s.shader_nodes("body", graph)
        self.assertEqual(s.generation, before)
        self.assertTrue(s.recipes("body")["modifiers"][0]["hide_target"])
        self.assertTrue(s.move("tool", delta=[-0.1, 0, 0])["rebuild"])
        result = s.commit()
        self.assertIn("body", result["changed"])
        self.assertAlmostEqual(result["geometry"]["body"]["volume"], 0.96, places=4)
        self.scene.verify()

    def test_embedded_maps(self):
        result = self.scene.shader_nodes("body", procedural())
        model, _ = read_glb(self.root / result["file"])
        self.assertEqual(len(model["images"]), 3)
        material = next(m for m in model["materials"] if m["name"] == "m_body")
        self.assertEqual(material["extensions"]["KHR_materials_clearcoat"]["clearcoatFactor"], 0.7)
        self.assertIn("normalTexture", material)
        self.assertTrue(result["geometry"]["body"]["uv_layers"])
        self.scene.shader_nodes("body", None)
        self.scene.verify()

    def test_modifiers(self):
        import numpy as np
        import trimesh as tm

        from agent3d.mesh_stage import _MeshObj
        from agent3d.modifiers import apply_stack

        src = tm.creation.box()
        target = _MeshObj("p_target", src.vertices, src.faces, {})
        target.translation = (0.1, 0.1, 0.1)
        for kind, params in {
            "mirror": {"bisect": True},
            "subdivision": {"levels": 2},
            "smooth": {},
            "voxel_remesh": {"pitch": 0.125},
            "retopology": {"pitch": 0.125},
            "bend": {"angle": 20},
            "twist": {"angle": 45},
            "solidify": {"thickness": 0.1},
            "array": {"curve": [[0, 0, 0], [1, 1, 0], [2, 1, 0]], "align": True, "count": 3},
            "lattice": {"offsets": np.zeros((2, 2, 2, 3)).tolist()},
            "surface_deform": {"bind": src.vertices.tolist(), "target": "target"},
            "shrinkwrap": {"target": "target", "strength": 0.2},
            "decimate": {"ratio": 0.7},
            "weighted_normal": {},
            "displace": {"graph": {"nodes": {"v": {"type": "wave"}}, "output": "v"}},
        }.items():
            with self.subTest(kind=kind):
                mo = _MeshObj("p_body", src.vertices, src.faces, {})
                apply_stack(mo, [dict(type=kind, key="k", **params)], {"target": target})
                out = tm.Trimesh(mo.verts, mo.faces, process=False)
                self.assertTrue(out.is_watertight)
                self.assertTrue(np.isfinite(out.vertices).all())
                if kind == "subdivision":
                    self.assertEqual(len(out.faces), 192)
                if kind == "surface_deform":
                    np.testing.assert_allclose(out.vertices, src.vertices + 0.1)

    def test_decimation_preserves_uv_seams(self):
        import numpy as np
        import trimesh as tm

        from agent3d.modifiers import simplify

        src = tm.creation.icosphere(subdivisions=2)
        uv = np.asarray(src.vertices)[:, :2].copy()
        positions = np.vstack((src.vertices, src.vertices[0]))
        faces = src.faces.copy()
        idx = np.argwhere(faces == 0)[0]
        faces[tuple(idx)] = len(src.vertices)
        uv = np.vstack((uv, [0.25, 0.25]))
        result, tex = simplify(tm.Trimesh(positions, faces, process=False), 160, uv)
        self.assertLess(len(result.faces), len(faces))
        seam = tex[np.linalg.norm(result.vertices - positions[0], axis=1) < 1e-8]
        self.assertEqual(len(seam), 2)
        np.testing.assert_allclose(seam, uv[[0, -1]])

    def test_mixed_layers_and_parameter_changes(self):
        graph = procedural()
        graph["nodes"].update(
            {
                "v": {"type": "voronoi", "scale": 4},
                "other": {
                    "type": "principled",
                    "color": "#b3cfee",
                    "anisotropy": "v",
                    "sheen": 0.5,
                },
                "mix": {"type": "mix_shader", "factor": "grain", "a": "s", "b": "other"},
            }
        )
        graph["output"] = "mix"
        result = self.scene.shader_nodes("body", graph)
        self.assertIn("body", result["changed"])
        model, _ = read_glb(self.root / result["file"])
        mat = next(m for m in model["materials"] if m["name"] == "m_body")
        self.assertIn("clearcoatTexture", mat["extensions"]["KHR_materials_clearcoat"])
        self.assertIn("anisotropyTexture", mat["extensions"]["KHR_materials_anisotropy"])

    @unittest.skipUnless(GPU, "Vulkan + CPU renderer required")
    def test_svgf_resident_history_and_reset(self):
        import numpy as np
        from unittest.mock import patch

        with patch.dict("os.environ", {"AGENT3D_GPU_POST": "on", "AGENT3D_DENOISER": "svgf"}):
            session = self.scene.session()

            def draw(**kwargs):
                frame = session.preview(backend="gpu", size=(99, 73), spp=2, passes=True, **kwargs)
                self.assertEqual(frame["postprocess"], "Vulkan + SVGF")
                self.assertFalse(frame["wavefront"])
                self.assertFalse(frame["restir_gi"])
                return frame["svgf_frame"], session.last_frame[0]

            step, initial = draw()
            self.assertEqual(step, 1)
            step, accumulated = draw()
            self.assertEqual(step, 2)
            self.assertFalse(np.array_equal(initial["raw"], accumulated["raw"]))
            np.testing.assert_array_equal(initial["object_id"], accumulated["object_id"])
            session.move("body", delta=[0.6, 0, 0])
            step, moved = draw()
            self.assertEqual(step, 3)
            self.assertFalse(np.array_equal(initial["object_id"], moved["object_id"]))
            self.assertTrue(np.isfinite(moved["raw"]).all())
            self.assertEqual(draw()[0], 4)
            session.update_material("body", color="#ce2911")
            self.assertEqual(draw()[0], 1)
            self.assertEqual(draw(region=(3, 5, 65, 53))[0], 1)
            self.assertEqual(draw(region=(3, 5, 65, 53))[0], 2)
            self.assertEqual(draw(region=(4, 5, 65, 53))[0], 1)
            step, reset = draw()
            self.assertEqual(step, 1)
            pan = {"at": [1.05, -4, 2], "look": [0.05, 0, 0], "fov": 38}
            self.assertEqual(draw(camera=pan)[0], 2)
            cut = {"at": [-1, 4, 2], "look": [0, 0, 0], "fov": 38}
            self.assertEqual(draw(camera=cut)[0], 1)
            step, returned = draw()
            self.assertEqual(step, 1)
            np.testing.assert_array_equal(reset["beauty"], returned["beauty"])
            beauty = session.preview(backend="gpu", size=(99, 73), spp=2, passes=False)
            self.assertTrue(beauty["wavefront"])
            self.assertTrue(beauty["restir_gi"])

    @unittest.skipUnless(GPU, "Vulkan + CPU renderer required")
    def test_vulkan_denoising_preserves_linear_passes(self):
        import numpy as np
        from unittest.mock import patch

        frames = []
        for mode in ("off", "vulkan"):
            with patch.dict("os.environ", {"AGENT3D_GPU_POST": "on", "AGENT3D_DENOISER": mode}):
                session = self.scene.session(name=mode)
                session.preview(backend="gpu", size=(173, 127), spp=8, passes=True)
                frames.append(session.last_frame[0])
        self.assertFalse(np.array_equal(frames[0]["beauty"], frames[1]["beauty"]))
        for key in ("raw", "variance", "object_id", "normal", "albedo"):
            np.testing.assert_array_equal(frames[0][key], frames[1][key])

    @unittest.skipUnless(GPU, "Vulkan + CPU renderer required")
    def test_gpu_material_edit_reuses_worker_and_refreshes_shader(self):
        import numpy as np

        s = self.scene.session()
        opts = dict(size=(64, 48), spp=8, passes=True)
        first = s.preview(backend="gpu", **opts)
        before = s.last_frame[0]["raw"].copy()
        s.update_material("body", color="#ce2911", clearcoat=0.8, sheen=0.3, aniso=0.4)
        after = s.preview(backend="gpu", **opts)
        self.assertEqual(first["renderer_pid"], after["renderer_pid"])
        self.assertIn(first["traversal"], ("VK_KHR_ray_query", "compute BVH"))
        self.assertEqual(first["traversal"], after["traversal"])
        self.assertTrue(after["postprocess"])
        gpu = s.last_frame[0]["raw"]
        self.assertTrue(np.isfinite(gpu).all())
        foreground = s.last_frame[0]["object_id"] > 0
        self.assertGreater(np.abs(gpu[foreground] - before[foreground]).mean(), 0.01)
        s.preview(backend="cpu", **opts)
        self.assertLess(np.abs(gpu - s.last_frame[0]["raw"]).mean(), 0.01)

    @unittest.skipUnless(GPU, "Vulkan + CPU renderer required")
    def test_shared_transport_and_resident_crop(self):
        import numpy as np

        s = self.scene.session()
        g = procedural()
        g["nodes"]["edge"] = {"type": "fresnel", "ior": 1.45}
        g["nodes"]["rim"] = {"type": "mix", "a": "tint", "b": "#ffffaa", "factor": "edge"}
        g["nodes"]["s"]["color"] = "rim"
        s.shader_nodes("body", g)
        frames = []
        for backend in ("cpu", "gpu"):
            s.preview(backend=backend, size=(96, 72), spp=5, passes=True)
            frames.append(s.last_frame[0])
        self.assertGreater(frames[0]["raw"].std(), 0.01)
        np.testing.assert_array_equal(frames[0]["object_id"], frames[1]["object_id"])
        self.assertLess(abs(frames[0]["raw"] - frames[1]["raw"]).mean(), 0.01)
        crop = s.preview(backend="gpu", size=(96, 72), region=(12, 16, 48, 32), spp=5, passes=True)
        self.assertTrue(crop["reused"])
        np.testing.assert_allclose(
            s.last_frame[0]["raw"], frames[1]["raw"][16:48, 12:60], atol=1e-4
        )
        self.assertFalse(s.move("body", delta=[0.6, 0, 0])["rebuild"])
        moved = s.preview(backend="gpu", size=(96, 72), spp=5, passes=True)
        self.assertEqual(moved["renderer_pid"], crop["renderer_pid"])
        self.assertEqual(moved["updated_primitives"], 1)
        gpu = s.last_frame[0]
        self.assertGreater(abs(gpu["raw"] - frames[1]["raw"]).mean(), 0.01)
        s.preview(backend="cpu", size=(96, 72), spp=5, passes=True)
        self.assertLess(abs(gpu["raw"] - s.last_frame[0]["raw"]).mean(), 0.01)
        report = s.compare_backends(size=(72, 48), spp=3, region=(12, 8, 36, 24))
        self.assertEqual(report["id_mismatch_fraction"], 0)
        self.assertTrue(Path(report["difference_x8"]).is_file())
