"""Regression tests for A02: reproducible benchmark resume, hashing, and aggregation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import benchmark_mountain_town as bm


class _InterruptAfterTwo(Exception):
    pass


def _fake_worker_factory(calls: list[dict], *, img_val: int = 128, ms_base: float = 10.0):
    def _mock(glb_path, doc, cameras, size, spp, mode, save_dir=None, save_indices=None, save_hdr_indices=None, extra_env=None):
        seed = int((doc.get("scene") or {}).get("render", {}).get("seed", 0))
        calls.append({"mode": mode, "seed": seed, "spp": spp, "cameras": len(cameras)})
        w, h = size
        img = np.full((h, w, 3), min(255, img_val + (seed % 7)), dtype=np.uint8)
        imgs = {}
        hdrs = {}
        idxs = set(range(len(cameras))) if save_indices is None else save_indices
        for idx in idxs:
            imgs[idx] = img
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img, "RGB").save(save_dir / f"frame_{idx:03d}.png")
            if save_hdr_indices and idx in save_hdr_indices:
                hdr = np.full((h, w, 3), 0.5, dtype=np.float32)
                hdrs[idx] = hdr
                if save_dir is not None:
                    np.save(save_dir / f"frame_{idx:03d}_hdr.npy", hdr)
        dt = ms_base + (seed % 5)
        return {
            "mode": mode,
            "label": mode,
            "requested_env": bm.MODE_ENV.get(mode, {}),
            "actual_flags": {
                "used_wavefront": False,
                "used_restir": False,
                "used_restir_gi": False,
                "used_adaptive": False,
                "used_svgf": mode == "svgf",
                "fallback_notes": [],
            },
            "device": "mock-gpu",
            "traversal": "mock",
            "postprocess": "SVGF",
            "worker_init_ms": 1.0,
            "cold_frame0_ms": dt,
            "median_ms": dt,
            "p95_ms": dt,
            "max_ms": dt,
            "frame_times_ms": [dt] * len(cameras),
            "gpu_profile": {},
            "gpu_memory": None,
            "peak_rss_mb": 1.0,
            "images": imgs,
            "hdr_frames": hdrs,
            "unavailable_counters": [],
        }
    return _mock


class TestBenchmarkResume(unittest.TestCase):
    def test_resume_after_second_repeat_aggregates_without_rerun(self) -> None:
        calls: list[dict] = []
        orig_write = bm._atomic_write_json

        def _interrupt(path: Path, data: dict) -> None:
            orig_write(path, data)
            if path.name == "results.json" and len(data.get("completed_repeats", {}).get("svgf", [])) == 2:
                raise _InterruptAfterTwo("simulated stop after repeat 2")

        with tempfile.TemporaryDirectory() as td:
            args_base = [
                "bm", "--project", str(ROOT / "projects/mountain_town_v2"),
                "--camera", "static", "--frames", "1", "--repeats", "2",
                "--skip-ref", "--modes", "svgf", "--size", "32x18", "--output-dir", td,
                "--save-frames", "0",
            ]
            with patch.object(bm, "_run_worker_sequence", _fake_worker_factory(calls)):
                with patch.object(bm, "_atomic_write_json", _interrupt):
                    with patch.object(sys, "argv", args_base):
                        with self.assertRaises(_InterruptAfterTwo):
                            bm.main()
                self.assertEqual(len(calls), 2)

                # Resume MUST rebuild modes_data from the 2 saved repeats with 0 new worker calls!
                with patch.object(sys, "argv", args_base + ["--resume"]):
                    bm.main()
                self.assertEqual(len(calls), 2)
                d = json.loads((Path(td) / "results.json").read_text())
                self.assertEqual(len(d["completed_repeats"]["svgf"]), 2)
                self.assertIn("svgf", d["modes_data"])
                self.assertEqual(len(d["modes_data"]["svgf"]["repeat_medians_ms"]), 2)

                # Second resume with no changes still makes 0 worker calls
                with patch.object(sys, "argv", args_base + ["--resume"]):
                    bm.main()
                self.assertEqual(len(calls), 2)

    def test_deleted_png_and_corrupted_repeat_trigger_rerun(self) -> None:
        calls: list[dict] = []
        with tempfile.TemporaryDirectory() as td:
            args = [
                "bm", "--project", str(ROOT / "projects/mountain_town_v2"),
                "--camera", "static", "--frames", "1", "--repeats", "2",
                "--skip-ref", "--modes", "svgf", "--size", "32x18", "--output-dir", td,
                "--save-frames", "0",
            ]
            with patch.object(bm, "_run_worker_sequence", _fake_worker_factory(calls)):
                with patch.object(sys, "argv", args):
                    bm.main()
                self.assertEqual(len(calls), 2)

                # Delete saved PNG for repeat 0 -> resume must re-run ONLY repeat 0
                (Path(td) / "svgf" / "frame_000.png").unlink()
                with patch.object(sys, "argv", args + ["--resume"]):
                    bm.main()
                self.assertEqual(len(calls), 3)

                # Corrupt repeat 1 JSON -> resume must re-run repeat 1
                rep_files = sorted((Path(td) / "repeats").glob("svgf_r01_*.json"))
                self.assertTrue(rep_files)
                rep_files[0].write_text("{broken json")
                with patch.object(sys, "argv", args + ["--resume"]):
                    bm.main()
                self.assertEqual(len(calls), 4)

    def test_signature_change_invalidates_resume(self) -> None:
        calls: list[dict] = []
        with tempfile.TemporaryDirectory() as td:
            base = [
                "bm", "--project", str(ROOT / "projects/mountain_town_v2"),
                "--camera", "static", "--frames", "1", "--repeats", "1",
                "--skip-ref", "--modes", "svgf", "--size", "32x18", "--output-dir", td,
                "--save-frames", "0",
            ]
            with patch.object(bm, "_run_worker_sequence", _fake_worker_factory(calls)):
                with patch.object(sys, "argv", base + ["--seed", "42"]):
                    bm.main()
                self.assertEqual(len(calls), 1)
                # Changing seed must invalidate resume and re-run
                with patch.object(sys, "argv", base + ["--seed", "99", "--resume"]):
                    bm.main()
                self.assertEqual(len(calls), 2)

    def test_empty_modes_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            args = [
                "bm", "--project", str(ROOT / "projects/mountain_town_v2"),
                "--camera", "static", "--frames", "1", "--repeats", "1",
                "--skip-ref", "--modes", "", "--size", "32x18", "--output-dir", td,
            ]
            with patch.object(sys, "argv", args):
                with self.assertRaisesRegex(RuntimeError, "Empty benchmark result"):
                    bm.main()


if __name__ == "__main__":
    unittest.main()
