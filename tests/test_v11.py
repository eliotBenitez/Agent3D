"""Unit and integration tests for Agent3D v1.1 procedural stage ops and Cycles bloom/camera_track."""

import json
import tempfile
import unittest
from pathlib import Path

from agent3d.assembly import execute_scene
from agent3d.hybrid import render_blend_photo, render_blend_video
from agent3d.solid import compile_doc


def _sample_v11_doc():
    return {
        "mode": "solid",
        "params": {},
        "objects": {
            "drone": {
                "shape": ["box", 0.3, 0.3, 0.12],
                "material": {"color": "#2f3c52", "metallic": 0.8, "roughness": 0.28},
            },
            "rotor": {
                "shape": ["box", 0.4, 0.04, 0.015],
                "at": [0, 0, 0.09],
                "material": {"color": "#72ecff", "emissive": "#4ec5ff", "emission": 2.0},
            },
        },
        "blender_ops": [
            {
                "op": "terrain_slab",
                "name": "t1",
                "preset": "ridge",
                "bounds": [-2.0, 2.0, -1.5, 1.5],
                "res": [24, 18],
                "strata": [0.15, 0.4],
                "stones": 12,
                "contours": 3,
                "floor_z": -0.6,
            },
            {
                "op": "foliage",
                "name": "f1",
                "preset": "diorama_trees",
                "terrain_preset": "ridge",
                "trees": [[-1.0, 0.8, 0.8, 0.45]],
                "detail": "low",
            },
            {
                "op": "keyframe",
                "targets": ["drone", "rotor"],
                "parent_empty": "rig1",
                "frames": 12,
                "fps": 12,
                "path": [
                    {"t": 0.0, "at": [-0.8, 0.0, 2.2], "look": [0.0, 0.0, 2.0], "bank": 3.0},
                    {"t": 1.0, "at": [0.8, 0.0, 2.3], "look": [1.0, 0.0, 2.0], "bank": -3.0},
                ],
                "spin": {"id": "rotor", "axis": "z", "deg_per_sec": 720},
            },
            {
                "op": "beam_sweep",
                "name": "b1",
                "mode": "lidar_pulses",
                "frames": 12,
                "fps": 12,
                "emitter_id": "drone",
                "targets": [[0.0, 0.0, 0.5]],
                "phases": [[0.1, 0.8]],
            },
            {
                "op": "point_cloud",
                "name": "pc1",
                "frames": 12,
                "fps": 12,
                "sources": [
                    {"class": "ground", "targets": ["fx_terrain_t1"], "color": "#d59b72", "max_points": 40, "density_pitch": 0.5},
                ],
                "reveal": {"mode": "sweep_x", "start_s": 0.1, "end_s": 0.8, "batches": 4},
            },
            {
                "op": "label_3d",
                "name": "l1",
                "text": "ГРУНТ",
                "at": [0, -1.3, 0.5],
                "size": 0.18,
                "color": "#ffd565",
                "reveal": [0.0, 0.5],
                "frames": 12,
                "fps": 12,
            },
        ],
        "scene": {
            "world": {"color": "#0e1526", "strength": 0.3, "mist": {"density": 0.01, "color": "#5588cc"}},
            "lights": [{"kind": "area", "at": [-2, -3, 5], "look": [0, 0, 0.5], "power": 2400, "size": 4.0, "color": "#ffe2bb"}],
            "camera_track": [
                {"t": 0.0, "at": [-3.2, -5.2, 3.6], "look": [0, 0, 0.8], "fov": 40},
                {"t": 1.0, "at": [2.8, -5.0, 3.4], "look": [0, 0, 0.8], "fov": 40},
            ],
            "render": {"engine": "cycles", "look": "AgX - Medium High Contrast", "exposure": 0.1, "bloom": 0.4},
        },
    }


class TestV11Procedural(unittest.TestCase):
    def test_validate_new_ops_and_camera_track(self):
        doc = _sample_v11_doc()
        compiled = compile_doc(doc)
        self.assertIn("drone", compiled)
        self.assertIn("rotor", compiled)

    def test_reject_invalid_v11_fields(self):
        bad = _sample_v11_doc()
        bad["blender_ops"][0]["preset"] = "unknown_preset"
        with self.assertRaises(ValueError):
            compile_doc(bad)

        bad2 = _sample_v11_doc()
        bad2["scene"]["camera_track"] = [{"t": 0.0, "at": [0, -4, 2], "look": [0, 0, 0]}]
        with self.assertRaises(ValueError):
            compile_doc(bad2)

    def test_build_render_photo_and_mp4(self):
        doc = _sample_v11_doc()
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            res = execute_scene(proj, "apply", doc, 0, actor="test")
            self.assertEqual(res["revision"], 1)
            self.assertTrue(res["animation"]["animated"])
            blend = proj / res["file"]
            self.assertTrue(blend.exists())

            png = Path(td) / "hero.png"
            p_info = render_blend_photo(blend, doc, png, size="320x240", spp=4, frame=6, timeout=120)
            self.assertGreater(p_info["bytes"], 1000)

            mp4 = Path(td) / "clip.mp4"
            v_info = render_blend_video(blend, doc, mp4, fmt="mp4", frames=4, size="320x240", fps=12, spp=2, timeout=120)
            self.assertGreater(v_info["bytes"], 1000)

    def test_fx_stage_resolves_dollar_params(self):
        from agent3d.fx_stage import apply_fx_ops
        from agent3d.mesh_stage import _MeshObj
        from agent3d.solid import make_resolvers

        doc = {
            "mode": "solid",
            "params": {"lbl_z": 1.25, "lbl_sz": 0.22},
            "objects": {},
            "blender_ops": [
                {
                    "op": "label_3d",
                    "name": "p_lbl",
                    "text": "TEST",
                    "at": [0.0, -1.0, "$lbl_z"],
                    "size": "$lbl_sz",
                    "color": "#ffd565",
                }
            ],
        }
        num_fn, vec_fn = make_resolvers(doc["params"])
        objs = {}
        apply_fx_ops(doc, objs, _MeshObj, num_fn, vec_fn)
        self.assertIn("fx_lbl_p_lbl", objs)
        self.assertAlmostEqual(objs["fx_lbl_p_lbl"].translation[2], 1.258, places=4)


if __name__ == "__main__":
    unittest.main()
