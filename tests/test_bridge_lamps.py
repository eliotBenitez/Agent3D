"""Regression tests for C01: bridge lantern fixtures, mounting, and light manifest."""

from __future__ import annotations

import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from agent3d.assembly import execute_scene
from agent3d.glb_tools import read_glb
from mountain_town_v2 import build_v2


def _lamp_glow_points(glb_path: Path) -> np.ndarray:
    model, blob = read_glb(glb_path)
    node = next(n for n in model["nodes"] if n.get("name") == "p_lamp_glow")
    prim = model["meshes"][node["mesh"]]["primitives"][0]
    acc = model["accessors"][prim["attributes"]["POSITION"]]
    bv = model["bufferViews"][acc["bufferView"]]
    pts = np.ndarray(
        (acc["count"], 3),
        dtype="<f4",
        buffer=blob,
        offset=bv.get("byteOffset", 0) + acc.get("byteOffset", 0),
        strides=(bv.get("byteStride", 12), 4),
    )
    return pts.copy()


def check_bridge_lamps(
    glb_path: Path,
    lights: list[dict],
    lamps_manifest: list[dict] | None = None,
    *,
    max_dist: float = 0.30,
) -> list[str]:
    pts = _lamp_glow_points(glb_path)
    failures: list[str] = []
    bridge_lights = [l for l in lights if str(l.get("id", "")).startswith("bridge_lamp_")]
    if len(bridge_lights) != 12:
        failures.append(f"Expected 12 bridge lamps, got {len(bridge_lights)}")
    manifest_by_id = {m["id"]: m for m in (lamps_manifest or [])}
    for l in bridge_lights:
        x, y, z = l["at"]
        d = float(np.linalg.norm(pts - np.array([x, z, -y], dtype=np.float32), axis=1).min())
        if d > max_dist:
            failures.append(f"{l['id']} nearest lamp_glow vertex {d:.3f}m > {max_dist}m")
        if lamps_manifest is not None:
            m = manifest_by_id.get(l["id"])
            if not m or m.get("mount_type") != "bridge_parapet":
                failures.append(f"{l['id']} missing mount_type=bridge_parapet in lamps.json")
    return failures


class TestBridgeLamps(unittest.TestCase):
    def test_final_builds_all_12_bridge_lamps_and_spacing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "town"
            p.mkdir()
            doc, _stats = build_v2(p, profile="final", seed=42, weather_name="rainy_dusk")
            rev = execute_scene(p, "apply", doc, expected=0)
            glb_path = p / rev["file"]
            lights = doc["scene"]["lights"]
            lamps_meta = json.loads((p / "lamps.json").read_text())
            self.assertEqual(check_bridge_lamps(glb_path, lights, lamps_meta), [])

            bridge_meta = [m for m in lamps_meta if m["id"].startswith("bridge_lamp_")]
            self.assertEqual(len(bridge_meta), 12)
            for m in bridge_meta:
                self.assertEqual(m["mount_type"], "bridge_parapet")
                self.assertEqual(m["node"], "p_lamp_glow")

            # Standalone lamp minimum spacing >= 2.5m (using mount_type from lamps.json manifest)
            standalone_ids = {m["id"] for m in lamps_meta if m.get("mount_type") in ("pole", "bridge_parapet")}
            standalone = [l for l in lights if l.get("id") in standalone_ids]
            min_d = min(math.dist(a["at"][:2], b["at"][:2]) for a, b in itertools.combinations(standalone, 2))
            self.assertGreaterEqual(min_d, 2.5)

            # Negative test: shifting a bridge lamp off its fixture must FAIL check
            bad_lights = [dict(l) for l in lights]
            for l in bad_lights:
                if l["id"] == "bridge_lamp_0_0_0":
                    l["at"] = [l["at"][0] + 2.0, l["at"][1], l["at"][2]]
            self.assertTrue(check_bridge_lamps(glb_path, bad_lights, lamps_meta))


if __name__ == "__main__":
    unittest.main()
