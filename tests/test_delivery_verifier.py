"""Regression tests for H05: independent delivery integrity & acceptance verifier."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent3d.delivery_verify import (
    EXPECTED_IDS,
    build_manifest,
    publish_delivery_atomic,
    sha256_file,
    verify_delivery,
)


def _create_valid_delivery(root: Path, *, status_all: str = "PASS", label: str = "final") -> None:
    (root / "media").mkdir(parents=True, exist_ok=True)
    (root / "bench" / "restir").mkdir(parents=True, exist_ok=True)
    frame = root / "media" / "frame_000.png"
    frame.write_bytes(b"\x89PNG\r\n\x1a\nfake-png-data")
    video = root / "media" / "flythrough.mp4"
    video.write_bytes(b"fake-mp4-data")
    (root / "bench" / "restir" / "summary.json").write_text('{"ok": true}')
    results = {
        "config": {"glb_sha256": "abc123"},
        "modes_data": {
            "wf": {
                "requested_env": {"AGENT3D_WAVEFRONT": "on"},
                "actual_flags": {"used_wavefront": True, "fallback_notes": []},
                "repeat_medians_ms": [10.0, 10.2, 10.4],
                "median_ms": 10.2,
            }
        },
    }
    (root / "results.json").write_text(json.dumps(results, indent=2))
    ev_sha = sha256_file(frame)

    with (root / "acceptance.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Статус P4", "Доказательства P4", "SHA-256 доказательств"])
        for rid in EXPECTED_IDS:
            w.writerow([rid, status_all, "media/frame_000.png" if status_all == "PASS" else "", ev_sha if status_all == "PASS" else ""])

    manifest = build_manifest(root, run_id="test_run", build_id="test_build", status_label=label)
    publish_delivery_atomic(root, manifest)


class TestDeliveryVerifier(unittest.TestCase):
    def test_valid_delivery_passes_integrity_and_acceptance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _create_valid_delivery(d, status_all="PASS", label="final")
            self.assertTrue(verify_delivery(d, mode="integrity")["ok"])
            res = verify_delivery(
                d, mode="acceptance", expected_glb_sha="abc123",
                required_series=["media/flythrough.mp4"], require_restir=True,
            )
            self.assertTrue(res["ok"], res)

    def test_five_mandatory_negative_cases(self) -> None:
        # 1. Stale/replaced single JSON
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _create_valid_delivery(d)
            (d / "results.json").write_text('{"config": {"glb_sha256": "stale"}, "modes_data": {}}')
            res = verify_delivery(d, mode="integrity", expected_glb_sha="abc123")
            self.assertFalse(res["ok"])

        # 2. Corrupted frame hash
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _create_valid_delivery(d)
            (d / "media" / "frame_000.png").write_bytes(b"corrupted!")
            res = verify_delivery(d, mode="integrity")
            self.assertFalse(res["ok"])
            self.assertTrue(any("sha256_mismatch" in e for e in res["errors"]))

        # 3. Missing video file
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _create_valid_delivery(d)
            (d / "media" / "flythrough.mp4").unlink()
            res = verify_delivery(d, mode="integrity", required_series=["media/flythrough.mp4"])
            self.assertFalse(res["ok"])
            self.assertTrue(any("missing_file" in e for e in res["errors"]))

        # 4. Fake PASS without evidence
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _create_valid_delivery(d)
            rows = list(csv.reader((d / "acceptance.csv").read_text(encoding="utf-8").splitlines()))
            rows[1][2] = ""  # remove evidence for P01 while keeping PASS
            with (d / "acceptance.csv").open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(rows)
            m = build_manifest(d, run_id="test_run", build_id="test_build", status_label="final")
            publish_delivery_atomic(d, m)
            res = verify_delivery(d, mode="acceptance")
            self.assertFalse(res["ok"])
            self.assertTrue(any("fake_pass" in e for e in res["errors"]))

        # 5. Interrupted publish (leftover manifest.json.tmp)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _create_valid_delivery(d)
            (d / "manifest.json.tmp").write_text("{partial")
            res = verify_delivery(d, mode="integrity")
            self.assertFalse(res["ok"])
            self.assertIn("interrupted_publish_tmp_present", res["errors"])

    def test_honest_incomplete_passes_integrity_but_fails_acceptance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _create_valid_delivery(d, status_all="PARTIAL", label="intermediate")
            self.assertTrue(verify_delivery(d, mode="integrity")["ok"])
            self.assertFalse(verify_delivery(d, mode="acceptance")["ok"])


if __name__ == "__main__":
    unittest.main()
