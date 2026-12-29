"""Machine-readable scene validator & bounded safe auto-fix loop (D02, G03, G04).

Checks:
- Geometry/asset integrity & missing files/textures
- True duplicate lights (identical ID/kind/power/position — NEVER flags distinct lamps merely near each other)
- Metric scale anomalies & floating/unsupported objects
- Geometric doorway walkability verification (D02): sweeps a documented human box
  (0.65m x 0.65m x 1.80m) from street through doorway into interior floor against final GLB triangles
  (catches solid glass blocking the door!)
- Lighting limits / zero-power / overexposure indicators
- Profile target shortfalls (for stress profile)
- Image-space overexposure, underexposure, clipping & high noise proxy
- LOD imbalance risks

Separates severity & category: geometric_error | profile_shortfall | artistic_warning.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

HUMAN_WIDTH_M = 0.65
HUMAN_HEIGHT_M = 1.80


def _load_glb_world_triangles(glb_path: Path) -> tuple[np.ndarray, list[str]]:
    """Decode all non-hidden triangles in Agent3D Z-up world coords from a GLB file."""
    from agent3d.glb_tools import _world_matrices, read_glb

    model, bin_data = read_glb(glb_path)
    raw = memoryview(bin_data)
    accessors = model.get("accessors") or []
    views = model.get("bufferViews") or []

    def read_acc(idx: int) -> np.ndarray:
        acc = accessors[idx]
        bv = views[acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        comp = acc["componentType"]
        dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[comp]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        byte_len = count * ncomp * np.dtype(dtype).itemsize
        arr = np.frombuffer(raw[start : start + byte_len], dtype=dtype).copy()
        return arr.reshape(count, ncomp) if ncomp > 1 else arr

    # glTF Y-up -> Agent3D Z-up: (x, y, z) -> (x, -z, y)
    zup = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    wms = _world_matrices(model)
    tri_chunks: list[np.ndarray] = []
    mat_names: list[str] = []
    materials = model.get("materials") or []
    meshes = model.get("meshes") or []
    for ni, node in enumerate(model.get("nodes") or []):
        if "mesh" not in node:
            continue
        if (node.get("extras") or {}).get("a3d_hidden"):
            continue
        # Column-major 4x4 from _world_matrices -> row-major
        m_gltf = np.array(wms[ni], dtype=np.float64).reshape(4, 4).T
        m_zup = zup @ m_gltf
        for prim in meshes[node["mesh"]].get("primitives") or []:
            if "POSITION" not in prim.get("attributes", {}) or "indices" not in prim:
                continue
            mname = ""
            if "material" in prim and prim["material"] < len(materials):
                mname = str(materials[prim["material"]].get("name", ""))
            # Skip non-blocking precipitation streaks (never exclude terrain!)
            from agent3d.terrain import is_precipitation_name

            if is_precipitation_name(mname):
                continue
            pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float64)
            idx = read_acc(prim["indices"]).astype(np.int64).reshape(-1, 3)
            hom = np.concatenate([pos, np.ones((len(pos), 1))], axis=1)
            wpos = (hom @ m_zup.T)[:, :3]
            tris = wpos[idx]
            tri_chunks.append(tris)
            mat_names.extend([mname] * len(tris))
    if not tri_chunks:
        return np.zeros((0, 3, 3), dtype=np.float64), []
    return np.concatenate(tri_chunks, axis=0), mat_names


def _segment_intersects_triangles(
    p0: np.ndarray,
    p1: np.ndarray,
    tris: np.ndarray,
    mat_names: list[str],
) -> tuple[bool, str, np.ndarray | None]:
    """Check if line segment p0->p1 intersects any triangle (Moller-Trumbore, vectorized)."""
    if len(tris) == 0:
        return False, "", None
    d = p1 - p0
    seg_len = float(np.linalg.norm(d))
    if seg_len < 1e-6:
        return False, "", None
    # Broad-phase AABB filter
    lo = np.minimum(p0, p1) - 1e-4
    hi = np.maximum(p0, p1) + 1e-4
    tmin = tris.min(axis=1)
    tmax = tris.max(axis=1)
    mask = np.all(tmax >= lo, axis=1) & np.all(tmin <= hi, axis=1)
    cand_idx = np.nonzero(mask)[0]
    if len(cand_idx) == 0:
        return False, "", None
    ct = tris[cand_idx]
    v0 = ct[:, 0]
    e1 = ct[:, 1] - v0
    e2 = ct[:, 2] - v0
    h = np.cross(d[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-10
    if not np.any(ok):
        return False, "", None
    f = np.zeros_like(a)
    f[ok] = 1.0 / a[ok]
    s = p0[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,j->i", q, d)
    t = f * np.einsum("ij,ij->i", e2, q)
    hit = ok & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= 0.01) & (t <= 0.99)
    if not np.any(hit):
        return False, "", None
    hi_local = int(np.nonzero(hit)[0][0])
    gi = int(cand_idx[hi_local])
    pt = p0 + d * float(t[hi_local])
    return True, mat_names[gi], pt


def _tri_overlaps_aabb(t_local: np.ndarray, half_ext: np.ndarray) -> bool:
    """Exact triangle vs axis-aligned box overlap test (Separating Axis Theorem)."""
    if np.any(t_local.min(axis=0) > half_ext) or np.any(t_local.max(axis=0) < -half_ext):
        return False
    edges = t_local - np.roll(t_local, 1, axis=0)
    normal = np.cross(edges[0], edges[1])
    cross_axes = np.cross(edges[:, None, :], np.eye(3)).reshape(-1, 3)
    axes = np.vstack([normal[None, :], cross_axes])
    for ax in axes:
        if float(np.dot(ax, ax)) < 1e-16:
            continue
        r = float(np.dot(np.abs(ax), half_ext))
        proj = t_local @ ax
        if float(proj.min()) > r + 1e-8 or float(proj.max()) < -r - 1e-8:
            return False
    return True


def _light_exact_signature(lt: dict[str, Any]) -> tuple:
    """Full physical signature so distinct co-located lights are never deduplicated."""
    pos = lt.get("at", [0, 0, 0])
    look = lt.get("look")
    look_sig = (
        (round(float(look[0]), 2), round(float(look[1]), 2), round(float(look[2]), 2))
        if isinstance(look, (list, tuple)) and len(look) == 3
        else None
    )
    return (
        lt.get("kind", "point"),
        round(float(pos[0]), 2),
        round(float(pos[1]), 2),
        round(float(pos[2]), 2),
        str(lt.get("color", "#ffffff")).lower(),
        round(float(lt.get("power", 0.0)), 1),
        round(float(lt.get("size", 0.0)), 3),
        look_sig,
        round(float(lt.get("spot_angle", 0.0)), 3) if lt.get("spot_angle") is not None else None,
        round(float(lt.get("spot_blend", 0.0)), 3) if lt.get("spot_blend") is not None else None,
        round(float(lt.get("radius", 0.0)), 3) if lt.get("radius") is not None else None,
        round(float(lt.get("width", 0.0)), 3) if lt.get("width") is not None else None,
        round(float(lt.get("height", 0.0)), 3) if lt.get("height") is not None else None,
        round(float(lt.get("temperature", 0.0)), 1) if lt.get("temperature") is not None else None,
    )


def _support_hit_z(
    px: float,
    py: float,
    floor_z: float,
    tris: np.ndarray,
    tmin: np.ndarray,
    tmax: np.ndarray,
) -> float | None:
    """Cast a vertical ray downward to verify solid footing near floor_z."""
    if len(tris) == 0:
        return None
    z_top = floor_z + 0.35
    z_bot = floor_z - 0.55
    mask = (
        (tmin[:, 0] <= px + 1e-4)
        & (tmax[:, 0] >= px - 1e-4)
        & (tmin[:, 1] <= py + 1e-4)
        & (tmax[:, 1] >= py - 1e-4)
        & (tmax[:, 2] >= z_bot)
        & (tmin[:, 2] <= z_top)
    )
    cand = np.nonzero(mask)[0]
    if len(cand) == 0:
        return None
    p0 = np.array([px, py, z_top], dtype=np.float64)
    d = np.array([0.0, 0.0, z_bot - z_top], dtype=np.float64)
    ct = tris[cand]
    v0 = ct[:, 0]
    e1 = ct[:, 1] - v0
    e2 = ct[:, 2] - v0
    h = np.cross(d[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-10
    if not np.any(ok):
        return None
    f = np.zeros_like(a)
    f[ok] = 1.0 / a[ok]
    s = p0[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,j->i", q, d)
    t = f * np.einsum("ij,ij->i", e2, q)
    hit = ok & (u >= -1e-6) & (u <= 1.0 + 1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6) & (t >= 0.0) & (t <= 1.0)
    if not np.any(hit):
        return None
    hit_zs = z_top + t[hit] * (z_bot - z_top)
    valid = hit_zs[(hit_zs >= floor_z - 0.50) & (hit_zs <= floor_z + 0.25)]
    if len(valid) == 0:
        return None
    return float(valid.max())


def verify_interior_walkability(
    glb_path: Path,
    interiors: list[dict[str, Any]],
    *,
    human_width: float = HUMAN_WIDTH_M,
    human_height: float = HUMAN_HEIGHT_M,
    check_support: bool = True,
) -> dict[str, Any]:
    """D02 / P0.3: Volumetric OBB-SAT clearance and footing check through every doorway."""
    tris, mat_names = _load_glb_world_triangles(glb_path)
    if len(tris) > 0:
        d_pts = []
        for rec in interiors:
            dw = rec.get("doorway")
            if dw:
                d_pts.extend([dw["outside"], dw["inside"]])
        if d_pts:
            dp = np.asarray(d_pts, dtype=np.float64)
            u_lo = dp.min(axis=0) - np.array([human_width + 0.8, human_width + 0.8, 0.8])
            u_hi = dp.max(axis=0) + np.array([human_width + 0.8, human_width + 0.8, human_height + 0.6])
            tmin_all = tris.min(axis=1)
            tmax_all = tris.max(axis=1)
            keep = np.all(tmax_all >= u_lo, axis=1) & np.all(tmin_all <= u_hi, axis=1)
            kidx = np.nonzero(keep)[0]
            tris = tris[kidx]
            mat_names = [mat_names[int(i)] for i in kidx]
    tri_lo = tris.min(axis=1) if len(tris) > 0 else np.zeros((0, 3), dtype=np.float64)
    tri_hi = tris.max(axis=1) if len(tris) > 0 else np.zeros((0, 3), dtype=np.float64)

    results: list[dict[str, Any]] = []
    verified_count = 0
    step_clearance = 0.20
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for rec in interiors:
        dw = rec.get("doorway")
        if not dw:
            continue
        outside = np.asarray(dw["outside"], dtype=np.float64)
        inside = np.asarray(dw["inside"], dtype=np.float64)
        floor_z = float(dw.get("floor_z", outside[2]))
        horiz = inside[:2] - outside[:2]
        hlen = float(np.linalg.norm(horiz))
        if hlen < 1e-4:
            continue
        v = np.array([horiz[0] / hlen, horiz[1] / hlen, 0.0], dtype=np.float64)
        rot = np.stack([v, np.cross(z_axis, v), z_axis], axis=1)
        box_h = max(0.2, human_height - step_clearance)
        half_ext = np.array([hlen * 0.5, human_width * 0.5, box_h * 0.5], dtype=np.float64)
        center = np.array([
            0.5 * (outside[0] + inside[0]),
            0.5 * (outside[1] + inside[1]),
            floor_z + step_clearance + box_h * 0.5,
        ], dtype=np.float64)
        world_ext = np.abs(rot) @ half_ext

        blocked_by = None
        blocked_at = None
        if len(tris) > 0:
            cand_mask = np.all((tri_lo <= center + world_ext) & (tri_hi >= center - world_ext), axis=1)
            for ci in np.nonzero(cand_mask)[0]:
                t_local = (tris[ci] - center) @ rot
                if _tri_overlaps_aabb(t_local, half_ext):
                    blocked_by = mat_names[int(ci)] or "geometry"
                    centroid = tris[ci].mean(axis=0)
                    blocked_at = [round(float(val), 3) for val in centroid]
                    break

        support_z: list[float | None] = []
        supported = True
        support_issue: str | None = None
        if check_support:
            prev_z: float | None = None
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                px = float(outside[0] + (inside[0] - outside[0]) * t)
                py = float(outside[1] + (inside[1] - outside[1]) * t)
                sz = _support_hit_z(px, py, floor_z, tris, tri_lo, tri_hi)
                support_z.append(round(sz, 3) if sz is not None else None)
                if sz is None:
                    supported = False
                    support_issue = f"missing_support_at_t={t:.2f}"
                elif prev_z is not None and abs(sz - prev_z) > 0.35:
                    supported = False
                    support_issue = f"step_drop_{abs(sz - prev_z):.2f}m_at_t={t:.2f}"
                prev_z = sz

        ok = (blocked_by is None) and (supported if check_support else True)
        if ok:
            verified_count += 1
        results.append({
            "id": rec.get("id", "unknown"),
            "family": rec.get("family", ""),
            "interior": rec.get("interior", ""),
            "door_center": dw.get("door_center"),
            "outside": dw.get("outside"),
            "inside": dw.get("inside"),
            "walkable": ok,
            "blocked_by": blocked_by,
            "blocked_at": blocked_at,
            "supported": supported,
            "support_z": support_z,
            "support_issue": support_issue,
        })
    return {
        "human_envelope_m": [human_width, human_width, human_height],
        "checked_count": len(results),
        "verified_accessible_count": verified_count,
        "interiors": results,
    }


def validate_project(
    project_dir: Path,
    doc: dict[str, Any],
    stats: dict[str, Any] | None = None,
    rendered_images: dict[str, Path] | None = None,
    *,
    glb_path: Path | None = None,
    interiors: list[dict[str, Any]] | None = None,
    profile_targets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run read-only validation without mutating the project."""
    issues: list[dict[str, Any]] = []

    def add_issue(
        itype: str,
        obj_id: str,
        coords: list[float],
        severity: str,
        cam: str,
        action: str,
        detail: str = "",
        category: str = "geometric_error",
    ) -> None:
        issues.append({
            "type": itype,
            "category": category,
            "object_id": obj_id,
            "coords": [round(float(v), 3) for v in coords],
            "severity": severity,
            "verify_camera": cam,
            "suggested_action": action,
            "detail": detail,
        })

    # 1. Asset & texture integrity
    imports = doc.get("imports") or {}
    for name, item in imports.items():
        rel = item.get("file", "")
        if not rel or not (project_dir / rel).is_file():
            add_issue("missing_asset", name, [0, 0, 0], "error", "overview", "rebuild_asset", f"Missing {rel}", "geometric_error")
        sc = item.get("scale")
        if isinstance(sc, list) and len(sc) == 3:
            if any(abs(float(v)) < 1e-4 or abs(float(v)) > 100.0 for v in sc):
                add_issue("scale_anomaly", name, item.get("at", [0, 0, 0]), "error", "overview", "fix_metric_scale", f"scale={sc}", "geometric_error")

    tex_dir = project_dir / "textures"
    if tex_dir.is_dir():
        tex_files = list(tex_dir.glob("*.png"))
        if not tex_files:
            add_issue("missing_textures", "textures/", [0, 0, 0], "warning", "main_street", "regenerate_textures", category="geometric_error")

    # 2. Lights sanity: TRUE duplicates only (identical kind, power, color & exact coords!)
    lights = (doc.get("scene") or {}).get("lights") or []
    seen_exact: dict[tuple, str] = {}
    zero_power = 0
    for idx, lt in enumerate(lights):
        lid = lt.get("id", f"light_{idx}")
        pos = lt.get("at", [0, 0, 0])
        pwr = float(lt.get("power", 0))
        if pwr <= 0:
            zero_power += 1
            add_issue("zero_power_light", lid, pos, "info", "overview", "enable_or_remove_light", category="artistic_warning")
        elif pwr > 10000 and lt.get("kind") == "point":
            add_issue("overexposed_light", lid, pos, "warning", "main_street", "clamp_power_to_5000", f"power={pwr}", "artistic_warning")
        # Require full physical signature match so distinct co-located lamps (e.g. different size)
        # are NEVER falsely flagged as duplicates!
        sig = _light_exact_signature(lt)
        if sig in seen_exact:
            add_issue("duplicate_light", lid, pos, "warning", "overview", "deduplicate_exact_light", f"Exact duplicate of {seen_exact[sig]}", "geometric_error")
        else:
            seen_exact[sig] = lid

    # 3. Metric scale, LOD balance & profile targets
    if stats:
        if stats.get("buildings", 0) < 1:
            add_issue("empty_scene", "buildings", [0, 0, 0], "error", "overview", "rebuild_town", category="geometric_error")
        if stats.get("hero_interior_buildings", 0) < 2:
            add_issue("few_interiors", "interiors", [0, 0, 0], "warning", "interior_cafe", "add_interior_buildings", category="profile_shortfall")
        lod_counts = stats.get("tree_lod_counts") or []
        if len(lod_counts) >= 3 and sum(lod_counts) > 0:
            if lod_counts[0] == sum(lod_counts) and sum(lod_counts) > 500:
                add_issue("lod_all_hero", "trees", [0, 0, 0], "warning", "forest", "tune_lod_thresholds", category="artistic_warning")
        if profile_targets or stats.get("profile") == "stress":
            tgt = profile_targets or {
                "min_buildings": 78,
                "min_interiors": 20,
                "min_trees": 5000,
                "min_instanced_tris": 5_000_000,
                "min_active_lights": 512,
            }
            checks = [
                ("buildings", "min_buildings"),
                ("hero_interior_buildings", "min_interiors"),
                ("trees", "min_trees"),
                ("instanced_triangles", "min_instanced_tris"),
                ("active_analytic_lights", "min_active_lights"),
            ]
            for sk, tk in checks:
                if tk in tgt and stats.get(sk, 0) < tgt[tk]:
                    add_issue("profile_shortfall", sk, [0, 0, 0], "warning", "overview", f"increase_{sk}", f"{stats.get(sk, 0)} < {tgt[tk]}", "profile_shortfall")

    # 4. D02: Geometric doorway walkability check against final GLB
    walk_report = None
    if glb_path is not None and glb_path.is_file() and interiors:
        walk_report = verify_interior_walkability(glb_path, interiors)
        for item in walk_report["interiors"]:
            if not item["walkable"]:
                if item["blocked_by"] is not None:
                    add_issue(
                        "blocked_door",
                        item["id"],
                        item["blocked_at"] or item["door_center"] or [0, 0, 0],
                        "error",
                        "interior_cafe",
                        "clear_door_opening",
                        f"blocked_by={item['blocked_by']}",
                        "geometric_error",
                    )
                else:
                    add_issue(
                        "unsupported_door",
                        item["id"],
                        item["door_center"] or item["outside"] or [0, 0, 0],
                        "error",
                        "interior_cafe",
                        "add_entry_support",
                        f"support_issue={item.get('support_issue')}",
                        "geometric_error",
                    )

    # 5. Image checks: overexposure, darkness, high-frequency noise proxy
    if rendered_images:
        for cam_name, img_path in rendered_images.items():
            if not img_path.is_file():
                continue
            arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32)
            clipped_frac = float(np.mean(arr >= 253.0))
            mean_lum = float(np.mean(arr))
            diff_x = float(np.abs(np.diff(arr, axis=1)).mean())
            diff_y = float(np.abs(np.diff(arr, axis=0)).mean())
            if clipped_frac > 0.08:
                add_issue("overexposure", cam_name, [0, 0, 0], "warning", cam_name, "inspect_bright_emitters", f"clipped={clipped_frac:.3f}", "artistic_warning")
            if mean_lum < 12.0:
                add_issue("underexposure", cam_name, [0, 0, 0], "warning", cam_name, "increase_local_lighting", f"mean_luma={mean_lum:.1f}", "artistic_warning")
            if (diff_x + diff_y) * 0.5 > 22.0:
                add_issue("high_noise_or_detail", cam_name, [0, 0, 0], "info", cam_name, "increase_spp_or_svgf", f"edge_grad={(diff_x + diff_y)*0.5:.1f}", "artistic_warning")

    severities = {"error": 0, "warning": 0, "info": 0}
    categories = {"geometric_error": 0, "profile_shortfall": 0, "artistic_warning": 0}
    for it in issues:
        severities[it["severity"]] = severities.get(it["severity"], 0) + 1
        categories[it["category"]] = categories.get(it["category"], 0) + 1

    out: dict[str, Any] = {
        "ok": severities["error"] == 0,
        "issue_count": len(issues),
        "severities": severities,
        "categories": categories,
        "active_analytic_lights": len(lights) - zero_power,
        "issues": issues,
    }
    if walk_report is not None:
        out["walkability"] = walk_report
    return out


def bounded_autofix_loop(
    project_dir: Path,
    doc: dict[str, Any],
    stats: dict[str, Any] | None = None,
    *,
    max_iterations: int = 3,
    verify_render_fn: Callable[[dict[str, Any]], dict[str, Path]] | None = None,
    glb_path: Path | None = None,
    interiors: list[dict[str, Any]] | None = None,
    require_render_verification: bool = False,
) -> dict[str, Any]:
    """G04 / P0.5: Safe read-only audit -> draft -> unambiguous local fix -> re-validate -> rollback on regression.

    - NEVER deletes distinct lamps (uses full physical signature including size/look/spot params)
    - NEVER tweaks global exposure to mask local underexposure/overexposure
    - Stops on no progress, rollback, missing required render verification, or after max_iterations
    """
    draft = copy.deepcopy(doc)
    audit_log: list[dict[str, Any]] = []
    init_imgs = verify_render_fn(draft) if verify_render_fn else None
    initial = validate_project(project_dir, draft, stats, init_imgs, glb_path=glb_path, interiors=interiors)
    if require_render_verification and verify_render_fn is None:
        audit_log.append({"iteration": 0, "action": "stop_render_verification_required", "issues": initial["issue_count"]})
        return {
            "initial": initial,
            "final": initial,
            "audit_log": audit_log,
            "draft_doc": draft,
            "render_verified": False,
        }
    best_score = (
        initial["severities"]["error"] * 100
        + initial["severities"]["warning"] * 10
        + initial["severities"]["info"]
    )
    best_errors = initial["severities"]["error"]
    init_obj_count = len((draft.get("objects") or {})) + len((draft.get("imports") or {}))
    init_light_ids = {str(l.get("id", "")) for l in ((draft.get("scene") or {}).get("lights") or [])}

    for it_idx in range(1, max_iterations + 1):
        cur_imgs = verify_render_fn(draft) if (verify_render_fn and it_idx > 1) else init_imgs
        report = validate_project(project_dir, draft, stats, cur_imgs, glb_path=glb_path, interiors=interiors)
        if not report["issues"]:
            audit_log.append({"iteration": it_idx, "action": "stop_clean", "issues": 0})
            break

        cand = copy.deepcopy(draft)
        applied: list[str] = []
        scene = cand.setdefault("scene", {})
        lights = scene.get("lights") or []
        removed_ids: set[str] = set()

        for iss in report["issues"]:
            if iss["type"] == "duplicate_light":
                seen_exact: set[tuple] = set()
                dedup = []
                for lt in lights:
                    sig = _light_exact_signature(lt)
                    if sig not in seen_exact:
                        seen_exact.add(sig)
                        dedup.append(lt)
                    else:
                        removed_ids.add(lt.get("id", ""))
                if len(dedup) < len(lights):
                    lights = dedup
                    scene["lights"] = lights
                    applied.append(f"deduplicate_exact_lights:{sorted(removed_ids)}")
            elif iss["type"] == "overexposed_light":
                for lt in lights:
                    if lt.get("id") == iss["object_id"] and float(lt.get("power", 0)) > 5000:
                        lt["power"] = 5000.0
                        applied.append(f"clamp_light:{iss['object_id']}")

        if not applied:
            audit_log.append({"iteration": it_idx, "action": "stop_no_unambiguous_fix", "issues": report["issue_count"]})
            break

        new_imgs = verify_render_fn(cand) if verify_render_fn else None
        new_report = validate_project(project_dir, cand, stats, new_imgs, glb_path=glb_path, interiors=interiors)
        new_score = (
            new_report["severities"]["error"] * 100
            + new_report["severities"]["warning"] * 10
            + new_report["severities"]["info"]
        )
        new_obj_count = len((cand.get("objects") or {})) + len((cand.get("imports") or {}))
        lost_objects = new_obj_count < init_obj_count
        new_light_ids = {str(l.get("id", "")) for l in ((cand.get("scene") or {}).get("lights") or [])}
        # Only exact duplicate removal is permitted to shrink light count; never drop unique objects
        unauthorized_loss = lost_objects or (
            len(init_light_ids - new_light_ids) > 0
            and not any(a.startswith("deduplicate_exact_lights:") for a in applied)
        )
        # Never accept a candidate that loses objects, increases error count, or fails to improve total score
        if (not unauthorized_loss) and new_report["severities"]["error"] <= best_errors and new_score < best_score:
            draft = cand
            best_score = new_score
            best_errors = new_report["severities"]["error"]
            init_imgs = new_imgs
            audit_log.append({"iteration": it_idx, "action": "accepted", "applied": applied, "new_score": new_score})
        else:
            reason = "object_loss_detected" if unauthorized_loss else "regression_or_no_improvement"
            audit_log.append({"iteration": it_idx, "action": "rolled_back", "reason": reason, "applied": applied, "score": new_score, "best_score": best_score})
            break

    final_report = validate_project(project_dir, draft, stats, init_imgs, glb_path=glb_path, interiors=interiors)
    return {
        "initial": initial,
        "final": final_report,
        "audit_log": audit_log,
        "draft_doc": draft,
        "render_verified": verify_render_fn is not None,
    }
