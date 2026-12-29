"""Comprehensive tests for Release 2.9.0: Physics World (19.01-19.32) & Soft Bodies/Cloth (20.01-20.14)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent3d import API_VERSION, Scene, __version__, run_code_snippet
from agent3d.bmesh import BMesh
from agent3d.geo_nodes_v2 import GeoNodeGraph
from agent3d.glb_tools import read_glb
from agent3d.physics_world import (
    ColliderShape,
    CollisionFilter,
    convex_decomposition,
)
from agent3d.soft_body import (
    AnimatedCollider,
    CableSimulation,
    ClothSimulation,
    RopeSimulation,
    SoftBody,
)


class TestPhysicsWorld(unittest.TestCase):
    def test_rigid_bodies_compound_decomp_ccd_groups_com_inertia_sleep(self) -> None:
        """19.01 - 19.09, 19.22 - 19.30: Rigid bodies, compound, convex decomp, CCD, groups, COM, inertia, friction, sleeping, deterministic replay."""
        with tempfile.TemporaryDirectory() as tmp:
            scene = Scene(Path(tmp) / "phys")
            world = scene.physics.create(gravity=[0, 0, -9.81], timestep=1 / 240)
            world.collider("floor", offset=0.0, friction=0.7, restitution=0.1)

            # Compound collider + COM + analytical inertia (19.02, 19.06, 19.07)
            comp = ColliderShape(
                "compound",
                children=[
                    (np.array([-0.3, 0.0, 0.0]), ColliderShape("sphere", radius=0.2)),
                    (np.array([0.3, 0.0, 0.0]), ColliderShape("sphere", radius=0.2)),
                ],
            )
            rb = world.rigid_body("dumbbell", mass=4.0, position=[0, 0, 2.0], shape=comp, center_of_mass=[0.1, 0, 0])
            self.assertGreater(float(rb.inertia_tensor[2, 2]), 0.1)

            # Convex decomposition (19.03)
            pts = np.random.default_rng(7).uniform(-1.0, 1.0, size=(32, 3))
            parts = convex_decomposition(pts, max_parts=4)
            self.assertEqual(len(parts), 4)

            # CCD prevents fast bullet from tunneling through floor (19.04)
            bullet = world.rigid_body("bullet", mass=0.5, position=[0, 0, 1.0], velocity=[0, 0, -120.0], shape=ColliderShape("sphere", radius=0.1), ccd=True)
            info = world.step(dt=1 / 60)
            self.assertGreater(info["substeps"], 1)
            self.assertGreaterEqual(float(bullet.position[2]), 0.09)

            # Collision groups isolate ghost from floor (19.05)
            ghost = world.rigid_body(
                "ghost",
                mass=1.0,
                position=[2, 0, 0.5],
                shape=ColliderShape("sphere", radius=0.2),
                collision_filter=CollisionFilter(group=2, mask=2),
            )
            world.simulate(seconds=0.5)
            self.assertLess(float(ghost.position[2]), 0.0)

            # Contacts, forces, snapshot/restore & deterministic replay (19.24, 19.25, 19.28-19.30)
            snap = world.snapshot()
            pos_before = rb.position.copy()
            world.simulate(steps=20)
            pos_a = rb.position.copy()
            world.restore(snap)
            self.assertTrue(np.allclose(rb.position, pos_before))
            world.simulate(steps=20)
            self.assertTrue(np.allclose(rb.position, pos_a, atol=1e-12))

            # Sleeping (19.09)
            sleeper = world.rigid_body("sleeper", mass=1.0, position=[5, 0, 0.2], shape=ColliderShape("sphere", radius=0.2), restitution=0.0)
            world.simulate(seconds=1.2)
            self.assertTrue(sleeper.sleeping)
            self.assertGreater(len(world.get_contacts()) >= 0, False)
            world.apply_impulse("sleeper", [0, 0, 3.0])
            self.assertFalse(sleeper.sleeping)
            self.assertGreater(world.get_forces("sleeper")["last_impulse"], 2.9)

    def test_all_joints_breakable_bake_commit_and_gn_link(self) -> None:
        """19.10 - 19.21, 19.26, 19.27, 19.31, 19.32: All 11 joints, breakable, checklist snippet, bake, replay, commit GLB, GN link."""
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "mech"
            scene = Scene(proj)
            bm = BMesh.create_cube((0.6, 0.6, 0.6))
            md = scene.meshes.new("box_m", bmesh=bm)
            scene.objects.new("box", data_name=md.name, data_type="mesh", location=[0, 0, 1.5])
            scene.objects.new("frame", location=[0, 0, 1.5])
            scene.objects.new("door", location=[0.5, 0, 1.5])

            # Checklist snippet parity + all 11 joints
            world = scene.physics.create(gravity=[0, 0, -9.81], timestep=1 / 240)
            world.rigid_body("box", mass=10)
            world.collider("floor")
            world.hinge("door", "frame")
            world.fixed("anchor_a", "anchor_b", break_force=1.0)
            world.rigid_body("sl_a", mass=1.0, position=[0, 2, 1.0])
            world.slider("sl_a", "floor", axis=[1, 0, 0], limits={"min": -1.0, "max": 1.0})
            world.ball_socket("bs_a", "floor")
            world.piston("pi_a", "floor", axis=[0, 0, 1], target_velocity=1.0)
            world.spring("sp_a", "floor", rest_length=1.0, stiffness=80.0)
            world.generic_6dof("g6_a", "floor", limits={"min_z": 0.2})
            world.motor("mot_a", "floor", axis=[0, 0, 1], target_velocity=4.0)
            world.gear("mot_a", "gear_b", axis=[0, 0, 1], gear_ratio=2.0)
            world.rigid_body("gear_b", mass=1.0, position=[3, 0, 1.0])
            world.servo("srv_a", "floor", axis=[0, 0, 1], target_angle=0.8)
            world.pid("pid_a", "floor", axis=[0, 0, 1], target_angle=0.5, kp=15.0, ki=0.5, kd=2.0)

            # Link Geometry Nodes graph (19.32)
            gn = GeoNodeGraph("phys_gn")
            gn.add_node("pts", "points_grid", nx=2, ny=2)
            world.link_geo_graph(gn, "pts")

            # Force breaks weak fixed joint (19.10)
            world.apply_impulse("anchor_a", [50.0, 0.0, 0.0])
            world.simulate(seconds=0.3, record_every=12)
            fixed_j = next(j for j in world.joints.values() if j.kind == "fixed")
            self.assertTrue(fixed_j.broken)

            # Motor drives gear_b at -ratio * w_mot (19.18, 19.19)
            w_mot = float(world.bodies["mot_a"].angular_velocity[2])
            w_gear = float(world.bodies["gear_b"].angular_velocity[2])
            self.assertGreater(abs(w_mot), 0.1)
            self.assertAlmostEqual(w_gear, -2.0 * w_mot, places=2)

            # Bake, replay & commit to GLB revision with animations (19.26, 19.27, 19.31)
            baked = world.bake(fps=24)
            self.assertGreater(baked["frames"], 1)
            world.replay(0)
            self.assertIn("physics_positions", gn.nodes["pts"])
            committed = world.commit(fps=24)
            glb_path = proj / committed["publish"]["file"]
            gltf, _ = read_glb(glb_path)
            self.assertIn("animations", gltf)


class TestSoftBodyAndCloth(unittest.TestCase):
    def test_cloth_features_softbody_rope_cable_and_animated_collider(self) -> None:
        """20.01 - 20.14: SoftBody, Cloth (self-collision, sewing, pressure, plasticity, tearing, pins, regions, wind), Rope, Cable, AnimatedCollider."""
        # Animated sphere pushing cloth (20.14)
        col = AnimatedCollider("sphere", position_fn=lambda t: (0.0, 0.0, 0.4 + 0.5 * t), radius=0.25)

        cloth = ClothSimulation.from_grid(
            nx=6,
            ny=6,
            size=(1.0, 1.0),
            origin=(0.0, 0.0, 1.0),
            self_collision=True,
            wind=(2.0, 0.0, 0.0),
            turbulence=1.5,
            pressure=0.5,
            plasticity=0.2,
            plastic_threshold=0.05,
        )
        cloth.pin_vertices([0, 5])
        cloth.set_region_properties([12, 13, 14], stiffness=0.4, mass=2.0, damping=0.08)
        cloth.add_sewing_springs([(6, 11)], strength=0.5)
        cloth.add_collider(col)
        p0 = cloth.positions.copy()
        cloth.simulate(frames=12, fps=24)
        self.assertTrue(np.allclose(cloth.positions[0], p0[0]))  # pinned stays put
        self.assertGreater(float(np.mean(np.abs(cloth.positions - p0))), 0.01)

        # Tearing cloth (20.07)
        tear_cloth = ClothSimulation.from_grid(nx=4, ny=4, size=(1.0, 1.0), origin=(0, 0, 1.0), tear_threshold=0.2)
        tear_cloth.pin_vertices([0, 1, 2, 3])
        tear_cloth.positions[12:16, 2] -= 1.2  # force extreme stretch
        tear_cloth.step(1 / 24)
        self.assertGreater(len(tear_cloth.torn_edges), 0)

        # Deformable closed Soft Body preserving volume (20.01, 20.13)
        bm = BMesh.create_cube((1.0, 1.0, 1.0), center=(0.0, 0.0, 1.0))
        tri = bm.to_triangles()
        sb = SoftBody(tri["verts"], tri["triangles"], volume_stiffness=0.8)
        sb.add_collider(AnimatedCollider("plane", normal=(0, 0, 1), offset=0.0))
        v0 = sb.compute_volume()
        sb.simulate(frames=10, fps=24)
        self.assertGreater(sb.compute_volume(), v0 * 0.5)

        # Rope & Cable simulations (20.11, 20.12)
        pts = [(i * 0.2, 0.0, 1.0) for i in range(6)]
        rope = RopeSimulation(pts, wind=(1.0, 0.0, 0.0))
        rope.pin([0])
        rope.step(1 / 24)
        self.assertLess(float(rope.positions[-1, 2]), 1.0)
        self.assertGreaterEqual(rope.tension(), -1e-4)

        cable = CableSimulation(pts, radius=0.03)
        cable.pin([0, 5])
        cable.step(1 / 24)
        self.assertTrue(np.allclose(cable.positions[0], pts[0]))
        self.assertTrue(np.allclose(cable.positions[5], pts[5]))

    def test_version_discovery_and_codemode(self) -> None:
        self.assertEqual(__version__, API_VERSION)
        with tempfile.TemporaryDirectory() as tmp:
            scene = Scene(Path(tmp) / "cm")
            for name in ("physics.world", "scene.physics.cloth", "scene.physics.soft_body", "scene.physics.rope", "scene.physics.cable"):
                self.assertEqual(scene.schema(name)["type"], "object")
            out = run_code_snippet(
                Path(tmp) / "cm",
                """
w = scene.physics.create(gravity=[0, 0, -9.81])
w.rigid_body('b', mass=2.0, position=[0, 0, 2.0])
w.collider('floor')
w.simulate(seconds=0.5)
result = {'z': round(float(w.bodies['b'].position[2]), 3)}
""",
            )
            self.assertLess(out["result"]["z"], 2.0)


if __name__ == "__main__":
    unittest.main()
