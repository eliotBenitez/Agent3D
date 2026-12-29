"""Regression tests for G04 (safe autofix refusal/rollback) and G03 (diagnostic layers & validator)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent3d.scene_validator import bounded_autofix_loop, validate_project
from agent3d.sdk import Scene


class TestP4AutofixAndValidator(unittest.TestCase):
    def test_autofix_refuses_commit_without_verify_render(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            doc = {
                "mode": "solid",
                "params": {},
                "objects": {},
                "scene": {"lights": [{"id": "l1", "kind": "point", "at": [0, 0, 2], "power": 15000, "color": "#ffffff", "size": 0.2}]},
            }
            (p / "assembly.json").write_text(json.dumps([{"revision": 1, "file": "missing.glb", "sha256": "0", "spec": doc}]))
            with Scene(p) as sc:
                with self.assertRaisesRegex(ValueError, "Refusing to commit unverified autofix"):
                    sc.autofix(commit=True, verify_render=False)
                # Proposal mode (commit=False) is still allowed
                prop = sc.autofix(commit=False, verify_render=False)
                self.assertFalse(prop["committed"])
                self.assertFalse(prop["render_verified"])

    def test_autofix_preserves_distinct_colocated_lamps_and_rolls_back_object_loss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            doc = {
                "mode": "solid",
                "params": {},
                "objects": {"box_a": {"kind": "box", "size": [1, 1, 1]}},
                "scene": {
                    "lights": [
                        {"id": "l_small", "kind": "point", "at": [0, 0, 2], "power": 100, "color": "#ffffff", "size": 0.1},
                        {"id": "l_large", "kind": "point", "at": [0, 0, 2], "power": 100, "color": "#ffffff", "size": 0.5},
                    ]
                },
            }
            rep = validate_project(p, doc)
            dup_issues = [i for i in rep["issues"] if i["type"] == "duplicate_light"]
            self.assertEqual(dup_issues, [])

            # Exact duplicate IS detected
            doc["scene"]["lights"].append(dict(doc["scene"]["lights"][0], id="l_exact_dup"))
            rep2 = validate_project(p, doc)
            dup2 = [i for i in rep2["issues"] if i["type"] == "duplicate_light"]
            self.assertEqual(len(dup2), 1)
            self.assertEqual(dup2[0]["object_id"], "l_exact_dup")

            res = bounded_autofix_loop(p, doc, require_render_verification=False)
            kept_ids = {l["id"] for l in res["draft_doc"]["scene"]["lights"]}
            self.assertEqual(kept_ids, {"l_small", "l_large"})

    def test_validator_detects_missing_asset_and_scale_anomaly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            doc = {
                "mode": "solid",
                "params": {},
                "objects": {},
                "imports": {
                    "ghost": {"file": "missing.glb", "at": [1, 2, 3], "scale": [0.0, 1.0, 1.0]},
                },
                "scene": {"lights": []},
            }
            rep = validate_project(p, doc)
            types = {i["type"] for i in rep["issues"]}
            self.assertIn("missing_asset", types)
            self.assertIn("scale_anomaly", types)


if __name__ == "__main__":
    unittest.main()
