"""Regression tests for H02: six real control project/camera pairs registry."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent3d.benchmark_registry import (
    SIX_CONTROL_SCENES,
    load_resolved_registry,
    validate_six_scenes_registry,
)


class TestSixScenesRegistry(unittest.TestCase):
    def test_real_six_scenes_registry_resolves_and_is_distinct(self) -> None:
        resolved = load_resolved_registry(ROOT)
        self.assertEqual(len(resolved), 6)
        self.assertEqual(
            [r["id"] for r in resolved],
            ["material_lab", "factory", "lodge_lake", "lodge_deck", "lodge_dock", "interior_hall"],
        )
        # Must cover >= 4 real distinct GLBs (not one city GLB)
        self.assertGreaterEqual(len({r["glb_sha256"] for r in resolved}), 4)

    def test_rejects_town_camera_substitution(self) -> None:
        bad = copy.deepcopy(SIX_CONTROL_SCENES)
        bad[0]["project"] = "projects/mountain_town_v2"
        with self.assertRaisesRegex(ValueError, "Forbidden substitution"):
            validate_six_scenes_registry(bad, ROOT)

    def test_rejects_duplicate_entry(self) -> None:
        bad = copy.deepcopy(SIX_CONTROL_SCENES)
        bad[1] = copy.deepcopy(bad[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_six_scenes_registry(bad, ROOT)

    def test_rejects_missing_project(self) -> None:
        bad = copy.deepcopy(SIX_CONTROL_SCENES)
        bad[5]["project"] = "projects/does_not_exist_xyz"
        with self.assertRaisesRegex(ValueError, "Missing project"):
            validate_six_scenes_registry(bad, ROOT)


if __name__ == "__main__":
    unittest.main()
