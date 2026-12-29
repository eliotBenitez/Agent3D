"""Stage G Python SDK & Code Mode demo for Mountain Town 2 (G02).

Demonstrates:
1. Generating a town project from a different seed (seed=77)
2. Saving and auditing the spec with scene_validator & bounded_autofix_loop
3. Locating a building by ID & coords and MODIFYING ITS REAL GEOMETRY (plus moving 1 tree)
4. Verifying neighbor geometry hashes remain 100% unchanged
5. Testing undo/redo (revision rollback) and reopening the project cleanly
6. Rendering two named control cameras on Vulkan RT
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import mountain_town_v2  # noqa: E402
from agent3d.assembly import execute_scene  # noqa: E402
from agent3d.glb_tools import read_glb  # noqa: E402
from agent3d.native_photo import render_native  # noqa: E402
from agent3d.scene_validator import bounded_autofix_loop, validate_project  # noqa: E402
from agent3d.town_arch import build_building_prototype  # noqa: E402


def _node_mesh_hashes(glb_path: Path) -> dict[str, str]:
    model, bin_data = read_glb(glb_path)
    out = {}
    views = model.get("bufferViews") or []
    accs = model.get("accessors") or []
    for nd in model.get("nodes") or []:
        if "mesh" not in nd:
            continue
        nm = nd.get("name", "")
        ex = nd.get("extras") or {}
        if ex.get("building_id"):
            key = f"bldg:{ex['building_id']}:{ex.get('material', nm)}"
        elif "instance_id" in ex and ex.get("part"):
            key = f"inst:{ex['instance_id']}:{ex['part']}"
        else:
            key = nm
        h = hashlib.sha256()
        for prim in model["meshes"][nd["mesh"]].get("primitives") or []:
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is not None:
                acc = accs[pos_idx]
                bv = views[acc["bufferView"]]
                st = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
                h.update(bin_data[st : st + acc["count"] * 12])
        out[key] = h.hexdigest()
    return out


def run_demo(out_dir: Path | None = None) -> dict:
    from agent3d.sdk import Scene

    with tempfile.TemporaryDirectory() as td:
        proj = Path(td) / "sdk_town"
        proj.mkdir()
        doc, stats = mountain_town_v2.build_v2(proj, profile="preview", weather_name="rainy_dusk", seed=77)
        rev0 = execute_scene(proj, "apply", doc, expected=0)
        hashes_before = _node_mesh_hashes(proj / rev0["file"])
        render_out = out_dir or (Path(td) / "renders")
        render_out.mkdir(parents=True, exist_ok=True)

        with Scene(proj) as scene:
            # P2.6: Render-verified safe bounded auto-fix loop
            autofix = scene.autofix(max_iterations=3, verify_render=True, render_size=(320, 180), render_spp=4)
            assert autofix["render_verified"] is True, "Expected render-verified autofix!"

            # P2.1: Actually move tree instance 0 inside trees_instanced.glb
            move_res = scene.move_instance(0, delta=[1.5, 0.8, 0.0], import_name="trees_instanced")
            assert move_res["moved_nodes"] >= 1, f"Expected tree_0 nodes moved: {move_res}"

            # P2.2: Rebuild an existing building (b_3) IN-PLACE without disturbing neighbors
            brecs = json.loads((proj / "buildings.json").read_text())
            target_b = next((b for b in brecs if b["id"] == "b_3"), brecs[-1])
            b_id = target_b["id"]
            b_pos = target_b["pos"]
            rebuild_res = scene.rebuild_building(
                b_id,
                floors=3,
                wall_mat="wall_terra",
                roof_mat="roof_slate",
            )
            assert rebuild_res["parts_built"] >= 2, rebuild_res
            rev_after = json.loads((proj / "assembly.json").read_text())[-1]
            hashes_after = _node_mesh_hashes(proj / rev_after["file"])

            # Verify ALL neighbor building geometry hashes remain 100% unchanged!
            changed_neighbors = [
                k for k, v in hashes_before.items()
                if f"bldg:{b_id}:" not in k and "inst:0:" not in k and "tree_0" not in k and k in hashes_after and hashes_after[k] != v
            ]
            assert not changed_neighbors, f"Unexpected neighbor geometry changes: {changed_neighbors[:5]}"

            # P2.3: Local cropped region render targeting rebuilt building
            reg_res = scene.render_region(
                render_out / "sdk_region_b3.png",
                size=(640, 360),
                target_pos=b_pos,
                target_radius=5.0,
                spp=4,
            )

            # P2.4: Full diagnostic AOV layers
            diag_res = scene.render_diagnostics(
                render_out / "diagnostics",
                layers=("beauty", "albedo", "normal", "depth", "primitive", "variance"),
                size=(480, 270),
                spp=4,
            )

            # P2.5: Reliable undo/redo (restore rev1 -> restore latest) + clean reopen
            rev_latest = scene.revision
            rev_undo = scene.restore(1)
            rev_redo = scene.restore(rev_latest)
            reopened = json.loads((proj / "assembly.json").read_text())
            assert len(reopened) >= 5, f"Expected >=5 revisions, got {len(reopened)}"

            # Full named cameras for visual review
            edited_doc = reopened[-1]["spec"]
            cams = edited_doc["scene"]["cameras"]
            renders = {}
            for cname in ("overview", "main_street"):
                rpath = render_out / f"sdk_{cname}.png"
                meta = render_native(proj / rev_redo["file"], edited_doc, rpath, 480, 270, 4, cams[cname], 120, vulkan=True)
                renders[cname] = meta
            report = scene.validate({k: Path(v["file"]) for k, v in renders.items()})

        summary = {
            "seed": 77,
            "revisions": [r["file"] for r in reopened],
            "neighbors_checked": len(hashes_before),
            "changed_neighbors": len(changed_neighbors),
            "moved_instance": move_res,
            "rebuilt_building": b_id,
            "region_render": reg_res,
            "diagnostics": list(diag_res["files"].keys()),
            "autofix_render_verified": autofix["render_verified"],
            "autofix_log": autofix["audit_log"],
            "stats": stats,
            "validation": report,
            "renders": renders,
        }
        (render_out / "sdk_demo_summary.json").write_text(json.dumps(summary, indent=2))
        return summary


if __name__ == "__main__":
    res = run_demo(ROOT / "renders" / "mountain_town_v2" / "sdk_demo")
    print(json.dumps({
        "ok": res["validation"]["ok"],
        "issues": res["validation"]["issue_count"],
        "neighbors_checked": res["neighbors_checked"],
        "changed_neighbors": res["changed_neighbors"],
        "revisions": res["revisions"],
    }, indent=2))
