import concurrent.futures
import importlib.util
import math
import subprocess
import sys
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from agent3d import DEMOS
from agent3d.factory_live import MAX_SESSIONS, factory_sessions
from agent3d.studio import factory_live, history


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Install the contacts extra")
class FactoryLiveTests(unittest.TestCase):
    root = DEMOS / "factory"

    @classmethod
    def setUpClass(cls):
        entries = history(cls.root)
        cls.rev = next(e["revision"] for e in entries if "contacts" in e["animation"]["clips"])

    def start(self):
        state = factory_live(self.root, self.rev, {"op": "start"})
        self.addCleanup(factory_live, self.root, self.rev, {"op": "stop", "token": state["token"]})
        return state

    def advance(self, run, **settings):
        data = {
            "op": "advance",
            "token": run["token"],
            "steps": 96,
            "grip": 1.5,
            "gravity": 9.81,
            "traction": 1.2,
        }
        return factory_live(self.root, self.rev, {**data, **settings})

    def test_change_grip_mid_lift_and_reset(self):
        run = self.start()
        self.assertEqual(run["parts"]["bot_visor"], "head")
        for _ in range(12):
            held = self.advance(run)
        self.assertGreater(held["forces"]["ear0+left"], 0)
        self.assertAlmostEqual(held["poses"]["head"][0][2], 3.44, places=2)
        for _ in range(6):
            dropped = self.advance(run, grip=0.005)
        self.assertEqual(dropped["step"], 3 * run["hz"])
        self.assertLess(dropped["poses"]["head"][0][2], 3)
        reset = factory_live(self.root, self.rev, {"token": run["token"], "op": "reset"})
        self.assertEqual(reset["step"], 0)
        self.assertEqual(reset["poses"], run["poses"])
        self.assertEqual(reset["penetration"], 0)
        for _ in range(18):
            carried = self.advance(run)
        self.assertAlmostEqual(carried["poses"]["head"][0][2], 3.44, places=2)

    def test_isolated_sessions_and_one_shot_impulse(self):
        first, second = self.start(), self.start()
        self.advance(first)
        self.advance(second)
        pushed = self.advance(first, impulse=6)
        unchanged = self.advance(second)
        self.assertLess(pushed["poses"]["robot"][0][1], unchanged["poses"]["robot"][0][1] - 0.02)
        settled = self.advance(first)
        self.assertAlmostEqual(
            pushed["poses"]["robot"][0][1], settled["poses"]["robot"][0][1], delta=0.005
        )
        moon = self.advance(second, gravity=1.62)
        self.assertLess(moon["forces"]["pallet+sole0"], unchanged["forces"]["pallet+sole0"])
        with self.assertRaises(ValueError):
            factory_live(DEMOS / "joint", self.rev, {"token": first["token"], "op": "reset"})

    def test_stop_reports_actuator_and_can_be_removed(self):
        run = self.start()
        self.assertEqual(run["mechanisms"]["loader_boom_0"], "loader_upper")
        reset = {"token": run["token"], "op": "reset"}
        with self.assertRaises(ValueError):
            factory_live(self.root, self.rev, dict(reset, obstacle="missing"))
        state = factory_live(self.root, self.rev, dict(reset, obstacle="pallet"))
        self.assertIsNotNone(state["obstacle"])
        for _ in range(14):
            state = self.advance(run)
        self.assertEqual(state["stall"]["drive"], "pallet")
        self.assertFalse(state["passed"])
        self.assertEqual(state["drives"]["pallet"]["load"], 1)
        cleared = factory_live(self.root, self.rev, reset)
        self.assertIsNone(cleared["obstacle"])
        self.assertIsNone(cleared["stall"])
        self.assertEqual(cleared["poses"], run["poses"])

    def test_reject_invalid_controls_without_advancing(self):
        run = self.start()
        for bad in (
            {"steps": 0},
            {"steps": 97},
            {"steps": True},
            {"gravity": math.nan},
            {"grip": -1},
            {"traction": 5},
            {"drag": 101},
            {"drag": -1},
            {"impulse": 21},
            {"impulse": "1"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.advance(run, **bad)
        self.assertEqual(self.advance(run, steps=1)["step"], 1)

    def test_rejects_non_contacts_revision_and_stopped_token(self):
        with self.assertRaises(ValueError):
            factory_live(self.root, 1, {"op": "start"})
        run = factory_live(self.root, self.rev, {"op": "start"})
        factory_live(self.root, self.rev, {"op": "stop", "token": run["token"]})
        with self.assertRaises(ValueError):
            self.advance(run)

    def test_session_eviction_at_cap(self):
        tokens = []
        for _ in range(MAX_SESSIONS + 1):
            state = factory_live(self.root, self.rev, {"op": "start"})
            tokens.append(state["token"])
        self.addCleanup(
            lambda: [factory_sessions.pop(t, None) for t in tokens]
        )
        with self.assertRaises(ValueError):
            self.advance({"token": tokens[0]}, steps=1)
        last = self.advance({"token": tokens[-1]}, steps=1)
        self.assertEqual(last["step"], 1)

    def test_concurrent_advance_across_sessions(self):
        first, second = self.start(), self.start()

        def step_session(run, impulse):
            return factory_live(
                self.root,
                self.rev,
                {
                    "op": "advance",
                    "token": run["token"],
                    "steps": 48,
                    "grip": 1.5,
                    "gravity": 9.81,
                    "traction": 1.2,
                    "impulse": impulse,
                },
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(step_session, first, 0)
            f2 = pool.submit(step_session, second, 6)
            r1, r2 = f1.result(), f2.result()
        self.assertEqual(r1["step"], 48)
        self.assertEqual(r2["step"], 48)
        self.assertLess(r2["poses"]["robot"][0][1], r1["poses"]["robot"][0][1])

    def test_studio_history_etag_and_304(self):
        with tempfile.TemporaryDirectory() as td:
            server = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "agent3d.studio",
                    "--no-browser",
                    "--port",
                    "0",
                    "--workspace",
                    td,
                    str(self.root),
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                url = server.stdout.readline().strip()
                with urlopen(f"{url}api/factory/history", timeout=30) as resp:
                    self.assertEqual(resp.status, 200)
                    etag = resp.headers.get("ETag")
                    self.assertTrue(etag)
                    body = resp.read()
                    self.assertGreater(len(body), 1000)
                req = Request(f"{url}api/factory/history", headers={"If-None-Match": etag})
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=30)
                self.assertEqual(ctx.exception.code, 304)
                self.assertEqual(ctx.exception.read(), b"")
            finally:
                server.terminate()
                server.wait(timeout=10)
                server.stdout.close()
