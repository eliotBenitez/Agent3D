import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Install the contacts extra")
class FactoryDriveTests(unittest.TestCase):
    def setUp(self):
        from agent3d.factory_physics import FactorySimulation
        from examples.factory_contacts import prepare

        self.run_line = FactorySimulation(prepare())

    def test_drag_changes_motion_and_load_without_reset(self):
        run = self.run_line
        self.assertEqual(run.model.nu, 12)
        run.advance(2 * run.hz)
        normal = run.drive_state()["pallet"]
        run.reset()
        run.advance(run.hz)
        run.configure(1.5, 1.2, 9.81, drag=25)
        run.advance(run.hz)
        loaded = run.drive_state()["pallet"]
        self.assertGreater(loaded["load"], normal["load"] + 0.3)
        self.assertGreater(loaded["error"], normal["error"] + 0.002)
        run.advance(run.total)
        report = run.report()
        self.assertTrue(report["passed"])
        for axis in report["axes"].values():
            self.assertLessEqual(axis["peak_effort"], axis["limit"])

    def test_mechanical_stops_trigger_and_latch_until_reset(self):
        run = self.run_line
        for drive in ("loader", "press", "installer", "pallet"):
            with self.subTest(drive=drive):
                run.reset(drive)
                run.advance(run.total)
                report = run.report()
                self.assertFalse(report["passed"])
                self.assertLess(report["max_penetration_mm"], 2)
                self.assertTrue(any("stop_" + drive in k for k in report["contacts"]))
                self.assertEqual(run.stall["drive"], drive)
                self.assertAlmostEqual(run.stall["effort"], run.stall["limit"])
                self.assertGreater(run.stall["error"], 0.02)
                stopped = run.step
                self.assertLess(stopped, run.total)
                run.advance(96)
                self.assertEqual(run.step, stopped)
        run.reset()
        run.advance(stopped + 96)
        self.assertIsNone(run.stall)
        self.assertFalse(any("stop_" in k for k in run.report()["contacts"]))
