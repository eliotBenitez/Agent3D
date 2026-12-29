"""Regression tests for F01: continuous closed-loop timeline and 54-part vehicle rigidity."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent3d.timeline import evaluate_boat, evaluate_town_state, evaluate_vehicle


class TestTimelineContinuity(unittest.TestCase):
    def test_closed_loop_no_jumps_across_two_cycles_at_15_30_60_fps(self) -> None:
        v0 = evaluate_vehicle(0, 0.0)
        loop_len = float(v0["loop_length"])
        speed = float(v0["speed"])
        cycle_sec = loop_len / speed
        total_sec = cycle_sec * 2.2

        for fps in (15, 30, 60):
            dt = 1.0 / fps
            n_steps = int(math.ceil(total_sec / dt))
            max_allowed = speed * dt * 1.15 + 0.02
            for vid in range(6):
                prev = None
                for i in range(n_steps):
                    cur = evaluate_vehicle(vid, i * dt)
                    self.assertFalse(cur["teleported"])
                    if prev is not None:
                        dx = cur["x"] - prev["x"]
                        dy = cur["y"] - prev["y"]
                        dz = cur["z"] - prev["z"]
                        d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
                        self.assertLessEqual(
                            d3,
                            max_allowed,
                            f"fps={fps} vid={vid} step={i} d3={d3:.3f} > {max_allowed:.3f}",
                        )
                        self.assertLessEqual(abs(dz), 0.35, f"fps={fps} vid={vid} step={i} dz={dz:.3f}")
                        if fps == 30:
                            # Separate P3 signal: never exceed 1.0 m/frame at 30 fps
                            self.assertLess(d3, 1.0)
                        # Wheel rotation must advance continuously
                        d_wheel = cur["wheel_angle"] - prev["wheel_angle"]
                        self.assertGreater(d_wheel, 0.0)
                    prev = cur

    def test_reverse_seek_pause_and_determinism(self) -> None:
        s_a = evaluate_town_state(4.25)
        _ = evaluate_town_state(19.8)  # jump forward
        s_b = evaluate_town_state(4.25)  # seek backward
        self.assertEqual(s_a, s_b)
        # Pause: repeated evaluation at same t returns identical transforms
        self.assertEqual(evaluate_vehicle(2, 7.5), evaluate_vehicle(2, 7.5))
        self.assertEqual(evaluate_boat(0, 3.2, -6.0), evaluate_boat(0, 3.2, -6.0))

    def test_six_vehicles_maintain_safe_separation(self) -> None:
        for i in range(120):
            t = i * (1.0 / 30.0)
            cars = [evaluate_vehicle(vid, t) for vid in range(6)]
            for a in range(6):
                for b in range(a + 1, 6):
                    dist = math.hypot(cars[a]["x"] - cars[b]["x"], cars[a]["y"] - cars[b]["y"])
                    self.assertGreater(dist, 5.0, f"Cars {a} and {b} too close at t={t:.2f}s: {dist:.2f}m")


if __name__ == "__main__":
    unittest.main()
