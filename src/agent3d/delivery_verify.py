"""Independent delivery integrity and acceptance verifier (H05).

Modes:
  --mode integrity   Verify hashes, references, run_id/build_id, 33 unique IDs, and
                     recomputed aggregates without re-rendering (allows honest
                     incomplete statuses like PARTIAL/BLOCKED/NOT_RUN).
  --mode acceptance  Additionally require 33/33 PASS, zero known failures, and all
                     mandatory benchmark/ReSTIR/video artifacts present.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

EXPECTED_IDS = [
    "P01", "P02",
    "A01", "A02", "A03", "A04",
    "B01", "B02", "B03", "B04", "B05",
    "C01", "C02",
    "D01", "D02", "D03",
    "E01", "E02", "E03", "E04",
    "F01", "F02", "F03",
    "G01", "G02", "G03", "G04", "G05",
    "H01", "H02", "H03", "H04", "H05",
]
VALID_STATUSES = {"PASS", "FAIL", "PARTIAL", "BLOCKED", "NOT_RUN"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    run_dir: Path,
    *,
    run_id: str,
    build_id: str,
    status_label: str = "intermediate",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a non-cyclic manifest.json with relative SHA-256 checksums for every file in run_dir."""
    root = run_dir.resolve()
    files: dict[str, dict[str, Any]] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel in ("manifest.json", "manifest.json.tmp", ".publish.lock"):
            continue
        files[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
    manifest = {
        "schema_version": "p4-manifest-v1",
        "run_id": run_id,
        "build_id": build_id,
        "status_label": status_label,
        "file_count": len(files),
        "files": files,
        "metadata": metadata or {},
    }
    return manifest


def publish_delivery_atomic(run_dir: Path, manifest: dict[str, Any]) -> Path:
    """Atomically write manifest.json only after verifying all listed files exist and match hashes."""
    root = run_dir.resolve()
    errors: list[str] = []
    for rel, info in manifest.get("files", {}).items():
        fp = root / rel
        if not fp.is_file():
            errors.append(f"missing_before_publish:{rel}")
        elif sha256_file(fp) != info["sha256"]:
            errors.append(f"hash_mismatch_before_publish:{rel}")
    if errors:
        raise RuntimeError(f"Refusing to publish corrupted delivery: {errors[:5]}")
    dest = root / "manifest.json"
    tmp = root / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(dest)
    return dest


def _check_json_result_file(path: Path, run_dir: Path, errors: list[str], *, check_glb_sha: str | None = None) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid_json:{path.relative_to(run_dir).as_posix()}:{exc}")
        return
    if not isinstance(data, dict):
        errors.append(f"non_object_json:{path.relative_to(run_dir).as_posix()}")
        return
    if "modes_data" in data and "config" in data:
        cfg = data["config"]
        if check_glb_sha and cfg.get("glb_sha256") and cfg.get("glb_sha256") != check_glb_sha:
            errors.append(f"stale_glb_sha:{path.relative_to(run_dir).as_posix()}")
        # Verify requested vs actual flags & non-empty repeats
        modes_data = data.get("modes_data") or {}
        if not modes_data:
            errors.append(f"empty_modes_data:{path.relative_to(run_dir).as_posix()}")
        for mname, mobj in modes_data.items():
            req = mobj.get("requested_env") or {}
            act = mobj.get("actual_flags") or {}
            if req.get("AGENT3D_WAVEFRONT") == "on" and not act.get("used_wavefront"):
                errors.append(f"wf_fallback_mismatch:{path.relative_to(run_dir).as_posix()}:{mname}")
            if act.get("fallback_notes"):
                errors.append(f"unexpected_fallback:{path.relative_to(run_dir).as_posix()}:{mname}")
            meds = mobj.get("repeat_medians_ms") or []
            if meds:
                import statistics
                expected_med = round(float(statistics.median(meds)), 2)
                if abs(float(mobj.get("median_ms", -1.0)) - expected_med) > 0.05:
                    errors.append(f"aggregate_mismatch:{path.relative_to(run_dir).as_posix()}:{mname}")


def verify_delivery(
    run_dir: Path,
    *,
    mode: str = "integrity",
    expected_glb_sha: str | None = None,
    required_series: list[str] | None = None,
    require_restir: bool = False,
) -> dict[str, Any]:
    """Verify a delivery directory in 'integrity' or 'acceptance' mode."""
    root = run_dir.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "mode": mode, "errors": ["missing_manifest_json"], "warnings": []}

    # Detect interrupted publication
    if (root / "manifest.json.tmp").exists():
        errors.append("interrupted_publish_tmp_present")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "mode": mode, "errors": [f"invalid_manifest_json:{exc}"], "warnings": []}

    run_id = manifest.get("run_id")
    build_id = manifest.get("build_id")
    if not run_id or not build_id:
        errors.append("missing_run_id_or_build_id")

    listed_files = manifest.get("files")
    if not isinstance(listed_files, dict) or not listed_files:
        errors.append("empty_manifest_files")
        listed_files = {}

    # Reject cyclic self-hashing
    if "manifest.json" in listed_files:
        errors.append("cyclic_manifest_self_hash")

    # Verify every file listed in manifest exists and matches SHA-256
    for rel, info in listed_files.items():
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            errors.append(f"unsafe_manifest_path:{rel}")
            continue
        fp = root / rel
        if not fp.is_file():
            errors.append(f"missing_file:{rel}")
            continue
        actual_sha = sha256_file(fp)
        if actual_sha != info.get("sha256"):
            errors.append(f"sha256_mismatch:{rel}")
        if info.get("bytes") is not None and fp.stat().st_size != int(info["bytes"]):
            errors.append(f"size_mismatch:{rel}")
        if fp.name == "results.json":
            _check_json_result_file(fp, root, errors, check_glb_sha=expected_glb_sha)

    # Verify acceptance.csv exists, has exact 33 unique IDs, valid statuses, and no fake PASS
    csv_path = root / "acceptance.csv"
    statuses: dict[str, str] = {}
    if not csv_path.is_file():
        errors.append("missing_acceptance_csv")
    else:
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = [str(r.get("ID") or "").strip() for r in rows]
        if len(ids) != len(set(ids)):
            errors.append("duplicate_ids_in_acceptance_csv")
        missing_ids = sorted(set(EXPECTED_IDS) - set(ids))
        extra_ids = sorted(set(ids) - set(EXPECTED_IDS))
        if missing_ids:
            errors.append(f"missing_checklist_ids:{missing_ids}")
        if extra_ids:
            errors.append(f"extra_checklist_ids:{extra_ids}")
        for r in rows:
            rid = str(r.get("ID") or "").strip()
            st = str(r.get("Статус P4") or r.get("status") or "").strip().upper()
            if st not in VALID_STATUSES:
                errors.append(f"invalid_status:{rid}:{st}")
            statuses[rid] = st
            if st == "PASS":
                ev = str(r.get("Доказательства P4") or r.get("evidence") or "").strip()
                ev_sha = str(r.get("SHA-256 доказательств") or r.get("evidence_sha256") or "").strip()
                if not ev:
                    errors.append(f"fake_pass_missing_evidence:{rid}")
                else:
                    # Evidence may contain semicolon/comma-separated paths relative to run_dir
                    first_ev = ev.split(";")[0].split(",")[0].strip()
                    if not (root / first_ev).is_file():
                        errors.append(f"fake_pass_missing_evidence_file:{rid}:{first_ev}")
                    elif first_ev not in listed_files:
                        errors.append(f"fake_pass_unlisted_evidence:{rid}:{first_ev}")
                if not ev_sha:
                    errors.append(f"fake_pass_missing_evidence_sha:{rid}")

    # Optional required series check (e.g. videos, bench dirs)
    for rel in required_series or []:
        if not (root / rel).is_file() and not (root / rel).is_dir():
            errors.append(f"missing_required_series:{rel}")

    if mode == "acceptance":
        non_pass = sorted(k for k, v in statuses.items() if v != "PASS")
        if non_pass:
            errors.append(f"acceptance_not_33_pass:{non_pass}")
        if manifest.get("status_label") not in ("final", "accepted"):
            errors.append(f"acceptance_non_final_label:{manifest.get('status_label')}")
        if require_restir:
            restir_dir = root / "bench" / "restir"
            if not restir_dir.is_dir() or not any(restir_dir.iterdir()):
                errors.append("missing_restir_comparison")

    counts = {st: sum(1 for v in statuses.values() if v == st) for st in sorted(VALID_STATUSES)}
    return {
        "ok": len(errors) == 0,
        "mode": mode,
        "run_id": run_id,
        "build_id": build_id,
        "file_count": len(listed_files),
        "status_counts": counts,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--mode", choices=("integrity", "acceptance"), default="integrity")
    parser.add_argument("--expected-glb-sha", default=None)
    parser.add_argument("--require-series", action="append", default=[])
    parser.add_argument("--require-restir", action="store_true")
    args = parser.parse_args()

    res = verify_delivery(
        args.run_dir,
        mode=args.mode,
        expected_glb_sha=args.expected_glb_sha,
        required_series=args.require_series,
        require_restir=args.require_restir,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
