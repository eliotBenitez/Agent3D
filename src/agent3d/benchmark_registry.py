"""Authoritative registry of the six real control project/camera pairs (H02)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Exact cameras from projects/*/assembly.json, demos/*/assembly.json, and examples/lodge_photo.py
SIX_CONTROL_SCENES: list[dict[str, Any]] = [
    {
        "id": "material_lab",
        "label": "Материалы (material_lab)",
        "project": "projects/material_lab",
        "camera_name": "default",
        "camera": None,
        "resolution": [640, 360],
        "reference_kind": "independent_cpu_or_high_spp_gpu",
        "ref_spp": 64,
        "world_time_sec": 0.0,
    },
    {
        "id": "factory",
        "label": "Фабрика (demos/factory)",
        "project": "demos/factory",
        "camera_name": "default",
        "camera": None,
        "resolution": [640, 360],
        "reference_kind": "independent_cpu_or_high_spp_gpu",
        "ref_spp": 64,
        "world_time_sec": 0.0,
    },
    {
        "id": "lodge_lake",
        "label": "Озеро (demos/lodge lake)",
        "project": "demos/lodge",
        "camera_name": "lake",
        "camera": None,
        "resolution": [640, 400],
        "reference_kind": "independent_cpu_or_high_spp_gpu",
        "ref_spp": 64,
        "world_time_sec": 0.0,
    },
    {
        "id": "lodge_deck",
        "label": "Терраса (demos/lodge deck)",
        "project": "demos/lodge",
        "camera_name": "deck",
        "camera": {
            "at": [3.68, -4.65, 2.56],
            "look": [2.03, -1.35, 2.02],
            "fov": 32.18,
            "focus": 3.58,
            "aperture": 0.0111,
        },
        "resolution": [640, 400],
        "reference_kind": "independent_cpu_or_high_spp_gpu",
        "ref_spp": 64,
        "world_time_sec": 0.0,
    },
    {
        "id": "lodge_dock",
        "label": "Причал (demos/lodge dock)",
        "project": "demos/lodge",
        "camera_name": "dock",
        "camera": {
            "at": [-1.04, -11.44, 1.2],
            "look": [-0.74, -7.2, 0.53],
            "fov": 28.68,
            "focus": 2.72,
            "aperture": 0.0126,
        },
        "resolution": [640, 400],
        "reference_kind": "independent_cpu_or_high_spp_gpu",
        "ref_spp": 64,
        "world_time_sec": 0.0,
    },
    {
        "id": "interior_hall",
        "label": "Интерьер (projects/interior_hall)",
        "project": "projects/interior_hall",
        "camera_name": "default",
        "camera": None,
        "resolution": [640, 360],
        "reference_kind": "independent_cpu_or_high_spp_gpu",
        "ref_spp": 64,
        "world_time_sec": 0.0,
    },
]


def _is_mountain_town_project(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").strip("/")
    return norm.endswith("mountain_town") or norm.endswith("mountain_town_v2") or norm.endswith("mountain_town_v2_stress")


def validate_six_scenes_registry(
    entries: list[dict[str, Any]],
    root: Path,
    *,
    allow_town_substitute: bool = False,
) -> list[dict[str, Any]]:
    """Validate 6 real distinct project/camera entries and resolve hashes & lighting metadata.

    Rejects:
    - fewer/more than 6 entries (or missing required fields)
    - duplicate entry IDs or duplicate (project, camera_name) pairs
    - missing project directories, assembly.json, or active GLB
    - substituting any mountain_town* project camera for one of the 6 control scenes
    - mismatched pinned glb_sha256 if specified
    """
    if len(entries) != 6:
        raise ValueError(f"Expected exactly 6 control scenes, got {len(entries)}")

    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    seen_glb_cam: set[tuple[str, str]] = set()
    resolved: list[dict[str, Any]] = []
    unique_projects: set[str] = set()

    for entry in entries:
        sid = str(entry.get("id") or "").strip()
        proj_rel = str(entry.get("project") or "").strip()
        cam_name = str(entry.get("camera_name") or "default").strip()
        if not sid or not proj_rel:
            raise ValueError(f"Invalid registry entry (missing id/project): {entry}")
        if sid in seen_ids:
            raise ValueError(f"Duplicate scene id in registry: {sid}")
        seen_ids.add(sid)

        if not allow_town_substitute and _is_mountain_town_project(proj_rel):
            raise ValueError(f"Forbidden substitution of mountain_town camera for control scene '{sid}': {proj_rel}")

        pair_key = (proj_rel.replace("\\", "/"), cam_name)
        if pair_key in seen_pairs:
            raise ValueError(f"Duplicate (project, camera) pair in registry: {pair_key}")
        seen_pairs.add(pair_key)

        proj_dir = (root / proj_rel).resolve()
        aj = proj_dir / "assembly.json"
        if not proj_dir.is_dir() or not aj.is_file():
            raise ValueError(f"Missing project or assembly.json for '{sid}': {proj_dir}")
        hist = json.loads(aj.read_text(encoding="utf-8"))
        if not hist:
            raise ValueError(f"Empty assembly.json for '{sid}': {aj}")
        rev_idx = entry.get("revision")
        rev = hist[-1] if rev_idx is None else hist[int(rev_idx) - 1]
        glb_path = proj_dir / rev["file"]
        if not glb_path.is_file():
            raise ValueError(f"Missing active GLB for '{sid}': {glb_path}")

        glb_sha = _sha256_file(glb_path)
        if entry.get("glb_sha256") and entry["glb_sha256"] != glb_sha:
            raise ValueError(f"GLB SHA-256 mismatch for '{sid}': expected {entry['glb_sha256']}, got {glb_sha}")

        spec = rev["spec"]
        cam = entry.get("camera")
        if cam is None:
            cam = (spec.get("scene") or {}).get("camera")
        if not isinstance(cam, dict) or "at" not in cam or "look" not in cam:
            raise ValueError(f"Invalid or missing camera for '{sid}'")

        cam_sha = hashlib.sha256(json.dumps(cam, sort_keys=True).encode()).hexdigest()
        if (glb_sha, cam_sha) in seen_glb_cam:
            raise ValueError(f"Duplicate (glb_sha256, camera_sha256) in registry for '{sid}'")
        seen_glb_cam.add((glb_sha, cam_sha))
        unique_projects.add(proj_rel)

        lights = (spec.get("scene") or {}).get("lights") or []
        spec_sha = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        lights_sha = hashlib.sha256(json.dumps(lights, sort_keys=True).encode()).hexdigest()
        resolved.append({
            "id": sid,
            "label": entry.get("label", sid),
            "project": proj_rel,
            "revision_number": rev.get("revision", len(hist)),
            "revision_file": rev["file"],
            "glb_sha256": glb_sha,
            "glb_bytes": glb_path.stat().st_size,
            "spec_sha256": spec_sha,
            "lights_sha256": lights_sha,
            "lights_count": len(lights),
            "camera_name": cam_name,
            "camera": cam,
            "camera_sha256": cam_sha,
            "resolution": entry.get("resolution", [640, 360]),
            "world_time_sec": float(entry.get("world_time_sec", 0.0)),
            "reference_kind": entry.get("reference_kind", "independent_cpu_or_high_spp_gpu"),
            "ref_spp": int(entry.get("ref_spp", 64)),
        })

    if len(unique_projects) < 4:
        raise ValueError(f"Control registry must span at least 4 distinct projects, got {sorted(unique_projects)}")
    return resolved


def load_resolved_registry(root: Path | None = None) -> list[dict[str, Any]]:
    base = Path(__file__).resolve().parent.parent.parent if root is None else Path(root)
    return validate_six_scenes_registry(SIX_CONTROL_SCENES, base)
