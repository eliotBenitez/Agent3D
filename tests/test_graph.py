import json
import os
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d.desk import HERE, DEMOS
from agent3d.graph import query, solve


def spec(name):
    return json.loads((HERE / "examples" / f"{name}.json").read_text())


class GraphTests(unittest.TestCase):
    def test_cycle(self):
        doc = spec("lamp")
        doc["objects"]["foot"]["on"] = ["cap"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            solve(doc)

    def test_mismatch(self):
        doc = spec("rack")
        doc["objects"]["right"]["size"][2] = 0.62
        with self.assertRaisesRegex(ValueError, "gap"):
            solve(doc)

    def test_intersection(self):
        doc = spec("rack")
        doc["objects"]["vessel"]["xy"] = [-0.31, 0]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            solve(doc)

    def test_no_support(self):
        doc = spec("lamp")
        doc["objects"]["cap"]["xy"] = [2, 2]
        with self.assertRaisesRegex(ValueError, "support"):
            solve(doc)

    def test_query(self):
        nodes = solve(spec("rack"))
        self.assertEqual(
            set(query(nodes, {"group": "decor", "on": "upper"})), {"vessel", "book"}
        )
        self.assertEqual(
            set(query(nodes, {"near": "upper", "radius": 0})),
            {"book", "vessel", "left", "right"},
        )

    def test_bad_input(self):
        for v in ["bad", -1, float("nan"), True]:
            doc = spec("lamp")
            doc["params"]["stem"] = v
            with self.assertRaises(ValueError):
                solve(doc)


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            params = StdioServerParameters(
                env={k: os.environ[k] for k in ("BA", "BOB") if k in os.environ},
                command=sys.executable,
                args=["-m", "agent3d.server", tmp],
            )
            async with stdio_client(params) as io, ClientSession(*io) as client:
                await client.initialize()

                async def call(action, data=None, expected=None, error=False):
                    res = await client.call_tool(
                        "assembly",
                        {"action": action, "data": data, "expected": expected},
                    )
                    self.assertEqual(res.is_error, error, res.content)
                    if not error:
                        return json.loads(res.content[0].text)

                first = await call("apply", spec("rack"), 0)
                second = await call("set", {"height": 0.84}, 1)
                self.assertEqual(first["pid"], second["pid"])
                self.assertTrue(second["reused_geometry"])
                self.assertNotIn("lower", second["changed"])
                r = await call("query", {"id": "book_b"})
                self.assertAlmostEqual(r["objects"]["book_b"]["bounds"][0][2], 1.025)
                await call("set", {"height": 0.65}, 1, True)
                await call("set", {"width": 0.25}, 2, True)
                self.assertEqual((await call("verify"))["revision"], 2)
                self.assertEqual(
                    (await call("rollback", expected=2))["sha256"], first["sha256"]
                )
                lamp = await call("apply", spec("lamp"), 3)
                self.assertFalse(lamp["reused_geometry"])
                self.assertEqual(lamp["pid"], first["pid"])
                edit = await call("set", {"stem": 0.7}, 4)
                self.assertEqual(edit["changed"], ["cap", "shade", "stem"])
                self.assertEqual((await call("verify"))["revision"], 5)
                await call("patch", {"stem": None}, 5, True)
                edited = await call("patch", {"shade": {"size": [0.46, 0.46, 0.32]}}, 5)
                self.assertEqual(edited["changed"], ["cap", "shade"])
                added = await call(
                    "patch", {"button": {"size": [0.02, 0.02, 0.02], "on": ["cap"]}}, 6
                )
                self.assertEqual(added["changed"], ["button"])
                deleted = await call("patch", {"button": None}, 7)
                self.assertEqual(deleted["changed"], ["button"])
