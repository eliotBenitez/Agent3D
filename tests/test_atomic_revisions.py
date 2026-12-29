"""Regression tests for G02: atomic revisioned metadata & sidecars."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from agent3d.assembly import execute_scene, recover_sidecars
from agent3d.glb_tools import read_glb
from agent3d.sdk import Scene
from mountain_town_v2 import build_v2


def _dir_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.iterdir()):
        if p.is_file() and not p.name.startswith(".") and p.name != ".lock":
            out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class TestAtomicRevisions(unittest.TestCase):
    def test_rebuild_undo_redo_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "town"
            p.mkdir()
            doc, _stats = build_v2(p, profile="preview", seed=91, weather_name="dry_day")
            execute_scene(p, "apply", doc, expected=0)

            b_start = json.loads((p / "buildings.json").read_text())
            b2 = b_start[2]
            bid = b2["id"]
            orig_floors = b2["floors"]
            new_floors = 3 if orig_floors != 3 else 2

            def snap() -> tuple[int, str, int, int, list, dict]:
                h = json.loads((p / "assembly.json").read_text())
                g = p / h[-1]["file"]
                m, _ = read_glb(g)
                rr = {r["id"]: r for r in json.loads((p / "buildings.json").read_text())}
                b2_nodes = len([n for n in m["nodes"] if (n.get("extras") or {}).get("building_id") == bid])
                tree0 = [n.get("translation") for n in m["nodes"] if (n.get("extras") or {}).get("instance_id") == 0]
                return (
                    len(h),
                    hashlib.sha256(g.read_bytes()).hexdigest(),
                    rr[bid]["floors"],
                    b2_nodes,
                    tree0,
                    {k: (v["pos"], v["floors"]) for k, v in rr.items() if k != bid},
                )

            rev1, sha1, fl1, n1, t1, nb1 = snap()
            self.assertEqual(rev1, 1)
            self.assertEqual(fl1, orig_floors)

            with Scene(p) as sc:
                sc.set_weather("rainy_dusk")
                sc.set_weather("dry_day")
                sc.move_instance(0, delta=[2.0, -1.5, 0.0], import_name="trees_instanced")
                rev_tree, sha_tree, fl_tree, n_tree, t_tree, nb_tree = snap()
                self.assertEqual(rev_tree, 4)
                self.assertNotEqual(t_tree, t1)

                sc.rebuild_building(bid, floors=new_floors, wall_mat="wall_terra")
                rev_reb, sha_reb, fl_reb, n_reb, t_reb, nb_reb = snap()
                self.assertEqual(rev_reb, 5)
                self.assertEqual(fl_reb, new_floors)
                self.assertNotEqual(n_reb, n_tree)
                self.assertEqual(nb_reb, nb_tree)  # neighbors untouched

                # Undo back to rev 4 -> GLB AND buildings.json must both revert!
                sc.restore(rev_tree)
                rev_undo, sha_undo, fl_undo, n_undo, t_undo, nb_undo = snap()
                self.assertEqual(rev_undo, 6)
                self.assertEqual(sha_undo, sha_tree)
                self.assertEqual(fl_undo, orig_floors)
                self.assertEqual(n_undo, n_tree)
                self.assertEqual(nb_undo, nb_tree)

                # Redo back to rev 5 -> GLB AND buildings.json must both advance!
                sc.restore(rev_reb)
                rev_redo, sha_redo, fl_redo, n_redo, t_redo, nb_redo = snap()
                self.assertEqual(rev_redo, 7)
                self.assertEqual(sha_redo, sha_reb)
                self.assertEqual(fl_redo, new_floors)
                self.assertEqual(n_redo, n_reb)

            # Reopen fresh Scene (restart) and restore original rev 1
            with Scene(p) as sc2:
                self.assertEqual(sc2.revision, 7)
                sc2.restore(1)
                _r, sha_r1, fl_r1, n_r1, t_r1, nb_r1 = snap()
                self.assertEqual(sha_r1, sha1)
                self.assertEqual(fl_r1, orig_floors)
                self.assertEqual(n_r1, n1)
                self.assertEqual(t_r1, t1)
                self.assertEqual(nb_r1, nb1)

    def test_apply_failure_leaves_all_files_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "town"
            p.mkdir()
            doc, _stats = build_v2(p, profile="preview", seed=91, weather_name="dry_day")
            execute_scene(p, "apply", doc, expected=0)
            bid = json.loads((p / "buildings.json").read_text())[2]["id"]
            before = _dir_hashes(p)
            before_floors = json.loads((p / "buildings.json").read_text())[2]["floors"]

            with Scene(p) as sc:
                with patch.object(Scene, "apply", side_effect=RuntimeError("simulated apply failure")):
                    with self.assertRaises(RuntimeError):
                        sc.rebuild_building(bid, floors=3 if before_floors != 3 else 2, wall_mat="wall_terra")

            after = _dir_hashes(p)
            self.assertEqual(before, after)
            self.assertEqual(json.loads((p / "buildings.json").read_text())[2]["floors"], before_floors)

    def test_stale_revision_conflict_and_crash_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "town"
            p.mkdir()
            doc, _stats = build_v2(p, profile="preview", seed=91, weather_name="dry_day")
            execute_scene(p, "apply", doc, expected=0)
            bid = json.loads((p / "buildings.json").read_text())[2]["id"]
            orig_b = (p / "buildings.json").read_text()

            # Two clients conflict on expected revision
            with Scene(p, actor="A") as a, Scene(p, actor="B") as b:
                rev_a = a.revision
                a.move_instance(0, delta=[1.0, 0.0, 0.0], import_name="trees_instanced")
                with self.assertRaisesRegex(ValueError, "Stale revision"):
                    b.apply(doc, expected=rev_a)

            # Simulate move + rebuild on building with door
            with Scene(p) as sc:
                sc.move_instance(bid, delta=[0.5, -0.25, 0.0], yaw_deg=15.0, import_name="buildings")
                moved_b = json.loads((p / "buildings.json").read_text())[2]
                self.assertNotEqual(moved_b["pos"], json.loads(orig_b)[2]["pos"])

            # Simulate crash leaving stale/corrupted working buildings.json
            expected_b = (p / "buildings.json").read_text()
            (p / "buildings.json").write_text('[{"corrupt": true}]')
            rec = recover_sidecars(p)
            self.assertTrue(rec["recovered"])
            self.assertEqual((p / "buildings.json").read_text(), expected_b)


if __name__ == "__main__":
    unittest.main()
