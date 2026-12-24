import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent3d.desk import HERE, DEMOS, execute
from agent3d.model import transforms


class Flow(unittest.IsolatedAsyncioTestCase):
    async def test_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = StdioServerParameters(
                env={k: os.environ[k] for k in ("BA", "BOB") if k in os.environ},
                command=sys.executable,
                args=["-m", "agent3d.server", tmp],
            )
            async with stdio_client(params) as io, ClientSession(*io) as client:
                await client.initialize()

                async def call(action, error=False, **args):
                    result = await client.call_tool("desk", {"action": action, **args})
                    self.assertEqual(result.is_error, error, result.content)
                    if not error:
                        return json.loads(result.content[0].text)

                first = await call("init")
                self.assertEqual(first["height_m"], 0.75)
                second = await call("resize", height=0.85, expected=1)
                self.assertEqual(second["changes"]["base"]["z_translation_m"], 0.1)
                self.assertLess(max(map(abs, second["contacts_m"].values())), 1e-5)
                await call("resize", height=0.95, expected=1, error=True)
                self.assertEqual((await call("status"))["revision"], 2)
                third = await call("rollback", expected=2)
                self.assertEqual(third["sha256"], first["sha256"])
                self.assertEqual(
                    (root / third["file"]).read_bytes(),
                    (root / first["file"]).read_bytes(),
                )
                self.assertEqual((await call("verify"))["height_m"], 0.75)

    async def test_reject_gap_and_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            execute(root, "init")
            bad = transforms(0.85)
            bad["base"] = (1, 0.1003)
            with (
                patch("agent3d.desk.transforms", return_value=bad),
                self.assertRaisesRegex(ValueError, "base wrong bounds"),
            ):
                execute(root, "resize", 0.85)
            self.assertEqual(execute(root, "status")["revision"], 1)
            self.assertFalse((root / "r002.glb").exists())
            (root / "r001.glb").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Damaged revision"):
                execute(root, "verify")


if __name__ == "__main__":
    unittest.main(verbosity=2)
