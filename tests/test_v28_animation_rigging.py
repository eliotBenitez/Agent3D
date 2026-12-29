"""Comprehensive tests for Release 2.8.0: Animation v2 (16.01-16.23) & Rigging v2 (17.01-17.24)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent3d import API_VERSION, Scene, __version__, run_code_snippet
from agent3d.animate import validate_anim
from agent3d.animation_v2 import (
    ANIMATION_MAX_CLIPS,
    ANIMATION_MAX_FRAMES,
    Action,
    AnimationSystem,
    FCurve,
    NLAStrip,
    TimeRemapping,
)
from agent3d.api_registry import search_operations
from agent3d.errors import Agent3DError
from agent3d.geo_nodes_v2 import GeoNodeGraph
from agent3d.rigging_v2 import (
    Armature,
    CorrectiveShapeKey,
    FacialRig,
    LipSyncGenerator,
    MotionLibrary,
    PoseSpaceDeformer,
    WeightMap,
    apply_foot_locking,
    compute_heat_diffusion_weights,
    evaluate_bendy_bone,
    export_bvh,
    generate_terrain_walk,
    import_bvh,
    retarget_action,
    skin_mesh_dual_quaternion,
    skin_mesh_lbs,
)
from agent3d.scene_data import SceneDataModel


class TestAnimationV2(unittest.TestCase):
    def test_checklist_snippet_and_fcurve_handles_interpolation_extrapolation(self) -> None:
        """16.01 - 16.05, 16.15: Exact checklist snippet, Bezier/Auto/Aligned handles, subframe & extrapolation."""
        with tempfile.TemporaryDirectory() as tmp:
            scene = Scene(Path(tmp) / "proj")
            door = scene.objects.new("door")
            scene.frame(1)
            door.rotation.z = 0
            door.keyframe("rotation.z")
            scene.frame(48)
            door.rotation.z = 100
            door.keyframe("rotation.z")
            fc = door.fcurve("rotation.z")
            fc.interpolation = "BEZIER"

            # Subframe evaluation (16.15)
            scene.frame(24.5)
            self.assertGreater(door.rotation.z, 40.0)
            self.assertLess(door.rotation.z, 60.0)

            # Explicit aligned handle preserves colinearity (16.03, 16.04)
            kf = fc.insert(24.0, 50.0, interpolation="BEZIER", handle_type="ALIGNED")
            kf.set_handles(right=(30.0, 80.0), left_type="ALIGNED", right_type="ALIGNED")
            dl = (kf.frame - kf.handle_left[0], kf.value - kf.handle_left[1])
            dr = (kf.handle_right[0] - kf.frame, kf.handle_right[1] - kf.value)
            cross = abs(dl[0] * dr[1] - dl[1] * dr[0])
            self.assertLess(cross, 1e-6)

            # Extrapolation CONSTANT vs LINEAR (16.05)
            f_lin = FCurve("x", extrapolation="LINEAR")
            f_lin.insert(0.0, 0.0, interpolation="LINEAR")
            f_lin.insert(10.0, 20.0, interpolation="LINEAR")
            self.assertAlmostEqual(f_lin.evaluate(15.0), 30.0, places=5)
            self.assertAlmostEqual(f_lin.evaluate(-5.0), -10.0, places=5)
            f_lin.extrapolation = "CONSTANT"
            self.assertAlmostEqual(f_lin.evaluate(15.0), 20.0, places=5)

    def test_fcurve_modifiers_noise_cycles_generator_limits(self) -> None:
        """16.06, 16.07: Noise, Cycles (REPEAT, REPEAT_OFFSET, MIRROR), Generator, Limits."""
        fc = FCurve("z")
        fc.insert(0.0, 0.0, interpolation="LINEAR")
        fc.insert(10.0, 5.0, interpolation="LINEAR")
        fc.add_modifier("cycles", mode_after="REPEAT_OFFSET", mode_before="MIRROR")
        self.assertAlmostEqual(fc.evaluate(20.0), 10.0, places=4)
        self.assertAlmostEqual(fc.evaluate(-5.0), 2.5, places=4)

        fc_gen = FCurve("g")
        fc_gen.add_modifier("generator", coefficients=[1.0, 2.0, 0.5])
        self.assertAlmostEqual(fc_gen.evaluate(4.0), 1.0 + 8.0 + 8.0, places=6)

        fc_noise = FCurve("n")
        fc_noise.insert(0.0, 0.0)
        fc_noise.insert(100.0, 0.0)
        fc_noise.add_modifier("noise", scale=8.0, strength=2.0, seed=42, depth=3)
        v1 = fc_noise.evaluate(12.5)
        v2 = fc_noise.evaluate(12.5)
        self.assertEqual(v1, v2)
        self.assertNotAlmostEqual(v1, fc_noise.evaluate(29.3), places=3)

        fc_lim = FCurve("l")
        fc_lim.insert(0.0, -10.0, interpolation="LINEAR")
        fc_lim.insert(10.0, 10.0, interpolation="LINEAR")
        fc_lim.add_modifier("limits", min_y=-2.0, max_y=3.0)
        self.assertAlmostEqual(fc_lim.evaluate(0.0), -2.0, places=6)
        self.assertAlmostEqual(fc_lim.evaluate(10.0), 3.0, places=6)

    def test_actions_slots_nla_time_remap_markers_baking_and_multitarget(self) -> None:
        """16.08 - 16.14, 16.16 - 16.23: Slots, NLA Override/Add, TimeRemap, MotionPath, Markers, Bake, Materials/GN/Modifiers/Lights."""
        dm = SceneDataModel("AnimScene")
        obj = dm.objects.new("hero", modifiers=[{"name": "twist1", "type": "simple_deform", "angle": 0.0}])
        mat = dm.materials.new("mat_hero", fields={"roughness": 0.2})
        light = dm.lights.new("key", power=100.0)
        dm.cameras.new("cam_a")
        dm.cameras.new("cam_b")
        gn = GeoNodeGraph("gn_hero")
        gn.add_node("pts", "points_grid", nx=4, ny=4)
        dm.animation.register_geo_graph("gn_hero", gn)

        # Multi-slot Action (16.08, 16.09)
        act = dm.animation.create_action("walk_cycle")
        act.create_slot("body", target_type="object")
        act.keyframe("location.x", 0, 0.0, slot_id="body", interpolation="LINEAR")
        act.keyframe("location.x", 10, 10.0, slot_id="body", interpolation="LINEAR")
        act.create_slot("fx", target_type="object")
        act.keyframe("location.z", 0, 0.0, slot_id="fx", interpolation="LINEAR")
        act.keyframe("location.z", 10, 2.0, slot_id="fx", interpolation="LINEAR")
        self.assertAlmostEqual(act.evaluate(5.0, slot_id="body")["location.x"], 5.0, places=5)
        self.assertAlmostEqual(act.evaluate(5.0, slot_id="fx")["location.z"], 1.0, places=5)

        # NLA Override & Additive blending (16.10 - 16.12)
        base_act = dm.animation.create_action("base")
        base_act.keyframe("location.y", 0, 2.0, interpolation="LINEAR")
        base_act.keyframe("location.y", 20, 2.0, interpolation="LINEAR")
        add_act = dm.animation.create_action("bump")
        add_act.keyframe("location.y", 0, 0.0, interpolation="LINEAR")
        add_act.keyframe("location.y", 10, 3.0, interpolation="LINEAR")
        add_act.keyframe("location.y", 20, 0.0, interpolation="LINEAR")
        nla = dm.animation.get_or_create_nla("object:hero")
        t1 = nla.add_track("Base")
        t1.add_strip(NLAStrip("base_strip", base_act, 0, 20, blend_type="REPLACE"))
        t2 = nla.add_track("Add")
        t2.add_strip(NLAStrip("add_strip", add_act, 0, 20, blend_type="ADD"))
        self.assertAlmostEqual(dm.animation.evaluate_target("object:hero", 10.0)["location.y"], 5.0, places=5)

        # Motion path (16.14)
        dm.animation.keyframe("object:hero", "location.x", 0.0, frame=0, interpolation="LINEAR")
        dm.animation.keyframe("object:hero", "location.x", 12.0, frame=24, interpolation="LINEAR")
        path = dm.animation.compute_motion_path(dm, "hero", 0, 24, step=6)
        self.assertGreater(path[-1]["arc_length"], 11.9)

        # Time remapping (16.13)
        dm.animation.time_remap = TimeRemapping(old_length=24.0, new_length=48.0)
        self.assertAlmostEqual(dm.animation.evaluate_target("object:hero", 24.0)["location.x"], 6.0, places=5)
        dm.animation.time_remap = TimeRemapping()

        # Markers & Camera Cuts (16.16, 16.17)
        dm.animation.add_marker("start", 1, camera="cam_a")
        dm.animation.add_marker("cut_wide", 25, camera="cam_b")
        self.assertEqual(dm.animation.active_camera(10), "cam_a")
        self.assertEqual(dm.animation.active_camera(30), "cam_b")

        # Baking (16.18)
        baked = dm.animation.bake_action("object:hero", 0, 20, step=5)
        self.assertAlmostEqual(baked.evaluate(10.0)["location.y"], 5.0, places=4)

        # Material / GN / Modifier / Light / World animation (16.19 - 16.22)
        dm.animation.keyframe("material:mat_hero", "fields.roughness", 0.8, frame=10, interpolation="LINEAR")
        dm.animation.keyframe("geo_nodes:gn_hero", "pts.nx", 8.0, frame=10, interpolation="LINEAR")
        dm.animation.keyframe("modifier:hero.twist1", "angle", 45.0, frame=10, interpolation="LINEAR")
        dm.animation.keyframe("light:key", "energy", 500.0, frame=10, interpolation="LINEAR")
        # World custom property must be explicitly under custom_properties.*
        dm.animation.keyframe("world:World", "custom_properties.exposure", 1.5, frame=10, interpolation="LINEAR")
        dm.animation.apply_to_scene_data(dm, frame=10)
        self.assertAlmostEqual(mat.fields["roughness"], 0.8, places=5)
        self.assertAlmostEqual(gn.nodes["pts"]["nx"], 8.0, places=5)
        self.assertAlmostEqual(obj.modifiers[0]["angle"], 45.0, places=5)
        self.assertAlmostEqual(light.energy, 500.0, places=5)
        self.assertAlmostEqual(dm.world.custom_properties["exposure"], 1.5, places=5)

        # Serialization round-trip
        dm2 = SceneDataModel.from_dict(dm.to_dict())
        self.assertEqual(dm2.animation.active_camera(30), "cam_b")
        self.assertAlmostEqual(dm2.animation.evaluate_target("object:hero", 10.0)["location.y"], 5.0, places=4)

        # Lifted limits (16.23): >480 frames and >12 clips
        self.assertGreater(ANIMATION_MAX_FRAMES, 1_000_000)
        self.assertGreater(ANIMATION_MAX_CLIPS, 1_000)
        meta = validate_anim(
            {
                "animation": {
                    "fps": 24,
                    "frames": 2400,
                    "clips": [f"clip_{i}" for i in range(20)],
                }
            },
            float,
            lambda v, n: v,
        )
        self.assertEqual(meta["frames"], 2400)
        self.assertEqual(len(meta["clips"]), 20)

    def test_review_regressions_animation(self) -> None:
        """Code review regressions: cycle validation, multi-slot independent binding, unapplied paths, NLA modes."""
        # Invalid cycle mode rejected
        fc = FCurve("x")
        with self.assertRaises(Agent3DError) as ctx:
            fc.add_modifier("cycles", mode_after="INVALID_MODE")
        self.assertEqual(ctx.exception.code, "E_INVALID_ARGUMENT")

        # Invalid interpolation rejected
        with self.assertRaises(Agent3DError):
            fc.insert(0.0, 1.0, interpolation="BOGUS")

        # Two objects bound to different slots of the SAME Action animating 'location.x'
        dm = SceneDataModel("SlotScene")
        door_l = dm.objects.new("door_l")
        door_r = dm.objects.new("door_r")
        shared = dm.animation.create_action("doors_open")
        shared.create_slot("left", target_type="object")
        shared.create_slot("right", target_type="object")
        shared.keyframe("location.x", 0.0, -1.0, slot_id="left", interpolation="LINEAR")
        shared.keyframe("location.x", 10.0, -2.0, slot_id="left", interpolation="LINEAR")
        shared.keyframe("location.x", 0.0, 1.0, slot_id="right", interpolation="LINEAR")
        shared.keyframe("location.x", 10.0, 2.0, slot_id="right", interpolation="LINEAR")
        dm.animation.bind_action("object:door_l", shared, slot_id="left")
        dm.animation.bind_action("object:door_r", shared, slot_id="right")
        dm.animation.apply_to_scene_data(dm, frame=10.0)
        self.assertAlmostEqual(door_l.location.x, -2.0, places=5)
        self.assertAlmostEqual(door_r.location.x, 2.0, places=5)

        # Typo property is NOT silently inserted into custom_properties and is reported in last_unapplied_paths
        dm.animation.keyframe("object:door_l", "rotaton.z", 45.0, frame=10.0)
        dm.animation.apply_to_scene_data(dm, frame=10.0)
        self.assertNotIn("rotaton", door_l.custom_properties)
        self.assertIn("object:door_l:rotaton.z", dm.animation.last_unapplied_paths)

        # Serialization preserves target_action_slots
        dm_rt = SceneDataModel.from_dict(dm.to_dict())
        self.assertEqual(dm_rt.animation.target_action_slots["object:door_l"], "left")
        self.assertEqual(dm_rt.animation.target_action_slots["object:door_r"], "right")

        # NLA blend_in/blend_out, repeat, reversed, solo, mute, SUBTRACT, MULTIPLY
        a_base = dm.animation.create_action("n_base")
        a_base.keyframe("v", 0.0, 10.0, interpolation="LINEAR")
        a_base.keyframe("v", 10.0, 10.0, interpolation="LINEAR")
        a_sub = dm.animation.create_action("n_sub")
        a_sub.keyframe("v", 0.0, 0.0, interpolation="LINEAR")
        a_sub.keyframe("v", 10.0, 4.0, interpolation="LINEAR")
        a_mul = dm.animation.create_action("n_mul")
        a_mul.keyframe("v", 0.0, 2.0, interpolation="LINEAR")
        a_mul.keyframe("v", 10.0, 2.0, interpolation="LINEAR")

        stack = dm.animation.get_or_create_nla("object:nla_obj")
        tr_b = stack.add_track("Base")
        tr_b.add_strip(NLAStrip("s_b", a_base, 0, 20, blend_type="REPLACE"))
        tr_s = stack.add_track("Sub")
        tr_s.add_strip(NLAStrip("s_s", a_sub, 0, 20, blend_type="SUBTRACT", repeat=2.0, reversed=True, blend_in=2.0))
        tr_m = stack.add_track("Mul", mute=True)
        tr_m.add_strip(NLAStrip("s_m", a_mul, 0, 20, blend_type="MULTIPLY"))

        # At frame 5: reversed a_sub evaluates at 10 - 5 = 5 -> 2.0; base=10 - 2 = 8.0; Mul muted
        self.assertAlmostEqual(stack.evaluate(5.0, dm.animation.actions)["v"], 8.0, places=5)
        # Unmute Mul: 8.0 * 2.0 = 16.0
        tr_m.mute = False
        self.assertAlmostEqual(stack.evaluate(5.0, dm.animation.actions)["v"], 16.0, places=5)
        # Solo Base only
        tr_b.solo = True
        self.assertAlmostEqual(stack.evaluate(5.0, dm.animation.actions)["v"], 10.0, places=5)


class TestRiggingV2(unittest.TestCase):
    def test_armature_edit_rest_collections_bbone_constraints_ik_fk(self) -> None:
        """17.01 - 17.09: Editable Armature, Rest/Edit Pose, Collections, Props, BBone, Constraints, Spline IK, Stretch To, IK/FK."""
        arm = Armature("HeroRig")
        with arm.edit_mode():
            arm.add_bone("root", (0, 0, 0), (0, 0, 0.5), collections=["core"], custom_properties={"side": "C"})
            arm.add_bone("upper", (0, 0, 0.5), (0, 0, 1.0), parent="root", collections=["limb"], bbone_segments=4)
            arm.add_bone("lower", (0, 0, 1.0), (0, 0, 1.5), parent="upper", collections=["limb"])
        self.assertEqual(arm.bones_in_collection("limb"), ["upper", "lower"])
        self.assertEqual(arm.pose_bones["root"]["side"], "C")

        # Bendy bone segments (17.07)
        eb = arm.edit_bones["upper"]
        eb.bbone_curveinx = 0.6
        w = arm.evaluate_pose()
        seg_mats = evaluate_bendy_bone(eb, w["upper"])
        self.assertEqual(len(seg_mats), 4)

        # Stretch To constraint (17.06)
        arm.pose_bones["root"].add_constraint("str", "stretch_to", target_point=(0, 0, 1.0))
        ws = arm.evaluate_pose()
        self.assertGreater(np.linalg.norm(ws["root"][:3, 1]), 1.9)  # doubled length
        arm.pose_bones["root"].constraints.clear()

        # Spline IK constraint (17.05)
        arm.pose_bones["lower"].add_constraint(
            "sik",
            "spline_ik",
            chain_count=2,
            curve_points=[(0, 0, 0.5), (0.3, 0.2, 1.0), (0.6, 0.0, 1.4)],
        )
        wsp = arm.evaluate_pose()
        self.assertGreater(float(wsp["lower"][0, 3]), 0.15)
        arm.pose_bones["lower"].constraints.clear()

        # 2-bone IK + IK/FK switching (17.03, 17.04)
        arm.pose_bones["lower"].add_constraint("leg_ik", "ik", target_point=(0.4, 0.0, 1.1), pole_point=(0.0, 1.0, 1.0), chain_count=2)
        arm.pose_bones["lower"].ik_fk_blend = 1.0
        w_ik = arm.evaluate_pose()
        tip_ik = w_ik["lower"][:3, 3] + w_ik["lower"][:3, 1] * arm.edit_bones["lower"].length
        self.assertLess(float(np.linalg.norm(tip_ik - np.array([0.4, 0.0, 1.1]))), 0.05)

        snap = arm.snap_fk_to_ik("lower")
        self.assertEqual(len(snap["snapped_bones"]), 2)
        arm.pose_bones["lower"].ik_fk_blend = 0.0
        w_fk = arm.evaluate_pose()
        self.assertLess(float(np.linalg.norm(w_fk["lower"][:3, 3] - w_ik["lower"][:3, 3])), 0.08)

    def test_dqs_heat_weights_weightmap_transfer_corrective_psd(self) -> None:
        """17.10 - 17.16: Dual Quaternion Skinning, Heat Diffusion Weighting, WeightMap edit/smooth/normalize/transfer, Corrective SK, PSD."""
        arm = Armature("Tube")
        with arm.edit_mode():
            arm.add_bone("b0", (0, 0, 0), (0, 0, 1))
            arm.add_bone("b1", (0, 0, 1), (0, 0, 2), parent="b0")

        # Cylinder ring vertices at z=1.0
        verts = []
        for z in (0.0, 0.5, 1.0, 1.5, 2.0):
            for k in range(8):
                ang = (k / 8.0) * 2.0 * math.pi
                verts.append([math.cos(ang) * 0.2, math.sin(ang) * 0.2, z])
        faces = []
        for zi in range(4):
            for k in range(8):
                k2 = (k + 1) % 8
                a, b = zi * 8 + k, zi * 8 + k2
                c, d = (zi + 1) * 8 + k2, (zi + 1) * 8 + k
                faces.append([a, b, c, d])
        v_arr = np.array(verts, dtype=np.float64)

        # Heat diffusion weights (17.11)
        wm = compute_heat_diffusion_weights(v_arr, faces, arm)
        for vi in range(len(v_arr)):
            self.assertAlmostEqual(sum(wm.weights[vi].values()), 1.0, places=5)

        # Edit, normalize & smooth (17.12, 17.13)
        wm.set_weight(16, "b0", 0.5)
        wm.set_weight(16, "b1", 0.5)
        wm.normalize(max_influences=2)
        wm.smooth(faces, iterations=2, factor=0.5)
        self.assertAlmostEqual(sum(wm.weights[16].values()), 1.0, places=5)

        # Transfer weights (17.14)
        dst_v = v_arr + np.array([0.01, -0.01, 0.02])
        wm_dst = wm.transfer_to(v_arr, dst_v, k=3)
        self.assertEqual(wm_dst.num_verts, len(dst_v))
        self.assertAlmostEqual(sum(wm_dst.weights[0].values()), 1.0, places=5)

        # DQS preserves ring radius better than LBS under 180-deg twist (17.10)
        arm.pose_bones["b1"].rotation_euler[:] = (0.0, 170.0, 0.0)
        # Note: bone axis is local Y pointing along world +Z, so Euler Y twists around the cylinder
        pose_m = arm.evaluate_pose(apply_constraints=False)
        tw_wm = WeightMap(len(v_arr), ["b0", "b1"])
        for vi in range(len(v_arr)):
            if abs(v_arr[vi, 2] - 1.0) < 1e-6:
                tw_wm.set_weight(vi, "b0", 0.5)
                tw_wm.set_weight(vi, "b1", 0.5)
            elif v_arr[vi, 2] < 1.0:
                tw_wm.set_weight(vi, "b0", 1.0)
            else:
                tw_wm.set_weight(vi, "b1", 1.0)
        v_dqs, _ = skin_mesh_dual_quaternion(v_arr, arm.rest_matrices, pose_m, tw_wm)
        v_lbs = skin_mesh_lbs(v_arr, arm.rest_matrices, pose_m, tw_wm)
        ring = np.arange(16, 24)
        r_dqs = float(np.mean(np.linalg.norm(v_dqs[ring, :2], axis=1)))
        r_lbs = float(np.mean(np.linalg.norm(v_lbs[ring, :2], axis=1)))
        self.assertGreater(r_dqs, 0.19)
        self.assertGreater(r_dqs, r_lbs)

        # Corrective Shape Key (17.15)
        arm.pose_bones["b1"].rotation_euler[:] = (45.0, 0.0, 0.0)
        csk = CorrectiveShapeKey("elbow_fix", np.zeros_like(v_arr), bone_name="b1", axis="x", angle_min_deg=0.0, angle_max_deg=90.0)
        self.assertAlmostEqual(csk.evaluate_weight(arm), 0.5, places=5)

        # Pose Space Deformation (17.16)
        psd = PoseSpaceDeformer(sigma=20.0)
        d0 = np.zeros((4, 3))
        d1 = np.ones((4, 3)) * 0.2
        psd.add_sample([0.0], d0)
        psd.add_sample([90.0], d1)
        self.assertTrue(np.allclose(psd.evaluate([90.0]), d1, atol=1e-4))

    def test_facial_lipsync_bvh_retarget_footlock_terrain_and_library(self) -> None:
        """17.17 - 17.24: FacialRig, LipSync, BVH round-trip, Retarget, Foot Lock, Terrain Walk, MotionLibrary."""
        # Facial Rig (17.17)
        fr = FacialRig("Face", num_verts=3)
        fr.bind_shape_key("mouth_smile_l", [[0.1, 0, 0], [0, 0, 0], [0, 0, 0]])
        fr.apply_expression("happy")
        deltas = fr.evaluate_deltas()
        self.assertGreater(float(deltas[0, 0]), 0.08)

        # Lip Sync (17.18)
        ls_act = LipSyncGenerator.from_text("hello mama", duration_sec=1.2, fps=24.0)
        self.assertGreater(len(ls_act.get_slot().fcurves), 1)
        self.assertGreater(max(ls_act.evaluate(f).get("facial.viseme_M", 0.0) for f in range(30)), 0.8)

        # BVH round-trip (17.20)
        src_arm = Armature("Src").apply_preset("biped", size=1.0)
        src_act = Action("Walk")
        src_act.keyframe("pose.pelvis.location.y", 0, 0.0, interpolation="LINEAR")
        src_act.keyframe("pose.pelvis.location.y", 10, 1.0, interpolation="LINEAR")
        src_act.keyframe("pose.thigh_l.rotation.x", 0, 20.0, interpolation="LINEAR")
        src_act.keyframe("pose.thigh_l.rotation.x", 10, -20.0, interpolation="LINEAR")
        bvh_txt = export_bvh(src_arm, src_act, 0, 10, fps=24.0)
        imp_arm, imp_act = import_bvh(bvh_txt)
        self.assertIn("pelvis", imp_arm.edit_bones)
        self.assertIn("thigh_l", imp_arm.edit_bones)
        self.assertAlmostEqual(imp_act.evaluate(10.0)["pose.thigh_l.rotation.x"], -20.0, places=3)

        # Retargeting to taller rig (17.19)
        dst_arm = Armature("Giant").apply_preset("biped", size=2.0)
        ret_act = retarget_action(src_arm, dst_arm, src_act, scale_root=True)
        self.assertAlmostEqual(ret_act.evaluate(10.0)["pose.pelvis.location.y"], 2.0, places=4)
        self.assertAlmostEqual(ret_act.evaluate(10.0)["pose.thigh_l.rotation.x"], -20.0, places=4)

        # Foot Locking & anti-slide (17.21, 17.22)
        sliding = {"foot_l": [(0.0 + i * 0.02, 0.0, 0.01) for i in range(10)] + [(0.2, 0.0, 0.15)]}
        locked, rep = apply_foot_locking(sliding, height_threshold=0.04)
        self.assertLess(rep["max_drift"], 1e-4)
        self.assertAlmostEqual(locked["foot_l"][5][0], 0.0, places=6)

        # Terrain-aware walk (17.23)
        terrain = lambda x, y: 0.3 * x + 0.1 * math.sin(y)
        walk_data = generate_terrain_walk(lambda t: (t * 4.0, 0.0), terrain, frames=24)
        for x, y, z in walk_data["foot_l"] + walk_data["foot_r"]:
            self.assertGreaterEqual(z + 1e-6, terrain(x, y))

        # Reusable Motion Library (17.24)
        with tempfile.TemporaryDirectory() as tmp:
            lib = MotionLibrary(root=Path(tmp) / "motions")
            self.assertIn("walk", lib.list_clips())
            self.assertIn("walk", lib.search_clips("locomotion"))
            lib.save_clip(src_act, tags=["custom", "biped"])
            lib2 = MotionLibrary(root=Path(tmp) / "motions")
            self.assertIn("Walk", lib2.list_clips())
            lib2.apply_clip("walk", dst_arm, 12.0)
            self.assertAlmostEqual(float(dst_arm.pose_bones["thigh_l"].rotation_euler[0]), -28.0, places=3)

    def test_review_regressions_rigging_security_and_hierarchy(self) -> None:
        """Code review regressions: path traversal, child constraint propagation, use_connect, BVH axes/order, foot lock drift."""
        # 1. Critical security: MotionLibrary rejects path traversal clip names
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "motions"
            lib = MotionLibrary(root=root)
            for bad_name in ("../../escape", "../evil", "/tmp/abs", "a/b", "a\\b", ""):
                with self.assertRaises(Agent3DError) as ctx:
                    lib.save_clip(Action(bad_name))
                self.assertEqual(ctx.exception.code, "E_INVALID_ARGUMENT")
            self.assertFalse((Path(tmp) / "escape.json").exists())
            with self.assertRaises(Agent3DError) as ctx:
                lib.get_clip("nonexistent_clip")
            self.assertEqual(ctx.exception.code, "E_OBJECT_NOT_FOUND")

        # 2. Hierarchy propagation: parent constraint moves children; use_connect snaps head to parent tail
        arm = Armature("Chain")
        with arm.edit_mode():
            arm.add_bone("pelvis", (0, 0, -0.5), (0, 0, 0.0))
            arm.add_bone("spine", (0, 0, 99.0), (0, 0, 0.5), parent="pelvis", use_connect=True)
            arm.add_bone("hand", (0, 0, 0.5), (0, 0, 0.8), parent="spine")
        self.assertTrue(np.allclose(arm.edit_bones["spine"].head, [0, 0, 0.0]))
        arm.pose_bones["pelvis"].add_constraint("fl", "floor", offset=0.2)
        w = arm.evaluate_pose()
        self.assertAlmostEqual(float(w["pelvis"][2, 3]), 0.2, places=5)
        self.assertAlmostEqual(float(w["spine"][2, 3]), 0.7, places=5)
        self.assertAlmostEqual(float(w["hand"][2, 3]), 1.2, places=5)

        # Cyclic bone hierarchy raises E_CYCLE_DETECTED
        cyc = Armature("Cycle")
        with self.assertRaises(Agent3DError) as ctx:
            with cyc.edit_mode():
                cyc.add_bone("a", (0, 0, 0), (0, 0, 1), parent="b")
                cyc.add_bone("b", (0, 0, 1), (0, 0, 2), parent="a")
        self.assertEqual(ctx.exception.code, "E_CYCLE_DETECTED")

        # 3. BVH Y-up <-> Z-up root translation round-trip + ZXY rotation order + missing file error
        src_arm = Armature("BvhSrc").apply_preset("biped", size=1.0)
        src_act = Action("MoveZ")
        src_act.keyframe("pose.pelvis.location.x", 0, 0.5, interpolation="LINEAR")
        src_act.keyframe("pose.pelvis.location.y", 0, 1.2, interpolation="LINEAR")
        src_act.keyframe("pose.pelvis.location.z", 0, 0.8, interpolation="LINEAR")
        bvh_txt = export_bvh(src_arm, src_act, 0, 0, fps=24.0)
        _ia, imp_act = import_bvh(bvh_txt)
        v = imp_act.evaluate(0.0)
        self.assertAlmostEqual(v["pose.pelvis.location.x"], 0.5, places=3)
        self.assertAlmostEqual(v["pose.pelvis.location.y"], 1.2, places=3)
        self.assertAlmostEqual(v["pose.pelvis.location.z"], 0.8, places=3)

        bvh_zxy = """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 90.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  End Site
  {
    OFFSET 0.0 20.0 0.0
  }
}
MOTION
Frames: 1
Frame Time: 0.041667
10.0 20.0 30.0 45.0 30.0 0.0
"""
        from scipy.spatial.transform import Rotation

        _za, zxy_act = import_bvh(bvh_zxy, scale=0.01)
        zv = zxy_act.evaluate(0.0)
        expected_xyz = Rotation.from_euler("ZXY", [45.0, 30.0, 0.0], degrees=True).as_euler("xyz", degrees=True)
        self.assertAlmostEqual(zv["pose.Hips.location.x"], 0.1, places=5)
        self.assertAlmostEqual(zv["pose.Hips.location.y"], -0.3, places=5)
        self.assertAlmostEqual(zv["pose.Hips.location.z"], 0.2, places=5)
        self.assertAlmostEqual(zv["pose.Hips.rotation.x"], expected_xyz[0], places=4)
        self.assertAlmostEqual(zv["pose.Hips.rotation.y"], expected_xyz[1], places=4)
        self.assertAlmostEqual(zv["pose.Hips.rotation.z"], expected_xyz[2], places=4)

        with self.assertRaises(Agent3DError) as ctx:
            import_bvh("/nonexistent/path/missing_clip.bvh")
        self.assertEqual(ctx.exception.code, "E_OBJECT_NOT_FOUND")

        # 4. Foot locking reports real drift_before > 0, drift_after == 0, and blends out on liftoff
        sliding = {
            "foot_l": [(i * 0.02, 0.0, 0.01) for i in range(10)]
            + [(0.20, 0.0, 0.15), (0.24, 0.0, 0.20), (0.28, 0.0, 0.20)]
        }
        locked, rep = apply_foot_locking(sliding, height_threshold=0.04, blend_out_frames=2)
        self.assertGreater(rep["drift_before"], 0.15)
        self.assertLess(rep["drift_after"], 1e-6)
        # Liftoff frame 10 blends smoothly instead of snapping straight to 0.20
        self.assertLess(locked["foot_l"][10][0], 0.15)
        self.assertGreater(locked["foot_l"][10][0], 0.0)
        # Invalid constraint & facial preset rejected
        with self.assertRaises(Agent3DError):
            arm.pose_bones["pelvis"].add_constraint("bad", "no_such_constraint")
        with self.assertRaises(Agent3DError):
            FacialRig().apply_expression("no_such_mood")

    def test_audit_fixes_glb_anim_armature_tx_and_discovery(self) -> None:
        """Audit fixes #4 (GLB animations), #5 (armature persistence), #6 (Transaction SDK), #7 (Discovery schemas)."""
        from agent3d.bmesh import BMesh
        from agent3d.glb_tools import read_glb

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "audit_proj"
            scene = Scene(proj)

            # #4: BMesh -> objects.new -> keyframes -> mid-frame -> publish_data_model -> GLB has 'animations'
            bm = BMesh.create_cube((1.0, 1.0, 1.0))
            mdata = scene.meshes.new("mover_mesh", bmesh=bm)
            obj = scene.objects.new("mover", data_name=mdata.name, data_type="mesh")
            scene.frame(1)
            obj.location.x = 0.0
            obj.keyframe("location.x")
            scene.frame(20)
            obj.location.x = 4.0
            obj.keyframe("location.x")
            scene.frame(10)
            pub = scene.publish_data_model()
            glb_path = proj / pub["file"]
            gltf, _bin_bytes = read_glb(glb_path)
            self.assertIn("animations", gltf)
            self.assertGreater(len(gltf["animations"]), 0)
            self.assertTrue(
                any(ch["target"]["path"] == "translation" for ch in gltf["animations"][0]["channels"])
            )

            # #5: create_armature registers in scene.armatures & persists across reopen
            arm = scene.create_armature("hero", preset="biped", size=1.0)
            self.assertIn("hero", scene.armatures)
            self.assertEqual(len(arm.edit_bones), 12)
            scene2 = Scene(proj)
            self.assertIn("hero", scene2.armatures)
            self.assertIsNotNone(scene2.armatures["hero"].armature)
            self.assertEqual(len(scene2.armatures["hero"].armature.edit_bones), 12)

            # #6: Transaction exposes frame(), objects, edit_mesh(), create_armature(), publish_data_model() + rollback
            with scene.transaction() as tx:
                self.assertEqual(tx.frame(5), 5.0)
                tx_obj = tx.objects.new("temp_tx_obj")
                tx_obj.location.z = 2.5
                tx.create_armature("temp_arm", preset="arm")
                with tx.edit_mesh("mover") as tbm:
                    top = tbm.faces.select(orientation="up")
                    top.inset(0.1)
                tx.publish_data_model()
                self.assertIn("temp_tx_obj", tx.objects)
                self.assertIn("temp_arm", tx.armatures)
                tx.rollback()
            self.assertNotIn("temp_tx_obj", scene.objects)
            self.assertNotIn("temp_arm", scene.armatures)

            # #7: Individual SDK method schemas available in Discovery
            for op_name in (
                "scene.render_photo",
                "scene.frame",
                "scene.create_armature",
                "scene.publish_data_model",
                "scene.edit_mesh",
                "scene.runtime_shader",
                "scene.vdb_grid",
                "scene.geo_graph",
                "scene.import_bvh",
                "scene.motion_library",
                "scene.facial_rig",
                "scene.lip_sync",
                "scene.curve_bezier",
                "scene.curve_nurbs",
                "scene.import_svg",
                "scene.text_3d",
                "scene.uv",
                "scene.sculpt_session",
                "scene.baker",
                "scene.save_data_model",
                "scene.create_scene",
                "scene.activate_scene",
                "scene.list_scenes",
            ):
                sch = scene.schema(op_name)
                self.assertIsInstance(sch, dict)
                self.assertEqual(sch.get("type"), "object")

    def test_version_discovery_and_codemode(self) -> None:
        self.assertEqual(__version__, API_VERSION)
        res_anim = search_operations("fcurve nla camera_cut")
        self.assertEqual(res_anim[0]["name"], "animation.v2")
        res_rig = search_operations("armature bvh lip_sync")
        self.assertEqual(res_rig[0]["name"], "rigging.v2")

        with tempfile.TemporaryDirectory() as tmp:
            out = run_code_snippet(
                Path(tmp) / "cm",
                """
door = scene.objects.new('door')
scene.frame(1)
door.rotation.z = 0
door.keyframe('rotation.z')
scene.frame(48)
door.rotation.z = 100
door.keyframe('rotation.z')
door.fcurve('rotation.z').interpolation = 'BEZIER'
scene.frame(24.5)
arm = scene.create_armature('hero', preset='biped')
result = {'rot': round(door.rotation.z, 2), 'bones': len(arm.edit_bones)}
""",
            )
            self.assertEqual(out["result"]["bones"], 12)
            self.assertGreater(out["result"]["rot"], 40.0)


if __name__ == "__main__":
    unittest.main()
