"""Unit and integration tests for Release 3.1.0:
- Section 15 (15.01-15.23): Programmable Compositor Node Graph
- Section 29 (29.11-29.15): Resource limits, restart recovery, previews, notifications, remote nodes
"""

from __future__ import annotations

import json
import struct
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from agent3d import API_VERSION, RemoteNode, ResourceLimits, Scene, __version__, run_code_snippet
from agent3d.compositor import CompositorGraph, _read_image_file
from agent3d.errors import Agent3DError
from agent3d.jobs import JobManager


def _make_test_a3cr(w: int = 8, h: int = 8) -> bytes:
    ranks = 3
    ids = np.zeros((h, w, ranks), dtype="<u4")
    cov = np.zeros((h, w, ranks), dtype="<f4")
    ids[:, :4, 0] = 42
    cov[:, :4, 0] = 0.8
    ids[:, 4:, 0] = 99
    cov[:, 4:, 0] = 1.0
    ids[2:6, 2:6, 1] = 42
    cov[2:6, 2:6, 1] = 0.2
    return b"A3CR" + struct.pack("<III", w, h, ranks) + ids.tobytes() + cov.tobytes()


class TestV31Compositor(unittest.TestCase):
    def test_checklist_snippet_and_exr_output(self):
        with tempfile.TemporaryDirectory() as td:
            with Scene(td) as scene:
                beauty_data = np.full((32, 32, 4), (0.3, 0.4, 0.6, 1.0), dtype=np.float32)
                beauty_data[14:18, 14:18, :3] = 5.0  # HDR hotspot for glare
                scene.compositor.set_buffer("beauty", beauty_data)

                comp = scene.compositor
                beauty = comp.render_layer("beauty")
                mist = comp.depth_fog(distance=150, density=0.2)
                image = comp.mix(beauty, mist)
                image = comp.glare(image, threshold=2.0)
                out = comp.output(image, "final.exr")

                exr_path = Path(out["path"])
                self.assertTrue(exr_path.is_file())
                self.assertGreater(exr_path.stat().st_size, 100)
                loaded = _read_image_file(exr_path)
                self.assertEqual(loaded.shape, (32, 32, 4))
                # Glare must raise luminance in neighborhood around hotspot
                self.assertGreater(float(loaded[12, 16, 0]), float(beauty_data[12, 16, 0]) * 0.5)

    def test_all_23_compositor_nodes_and_sequence(self):
        h, w = 24, 24
        img_a = np.full((h, w, 4), (0.6, 0.2, 0.1, 1.0), dtype=np.float32)
        img_a[8:16, 8:16] = (3.0, 2.5, 2.0, 1.0)
        img_b = np.full((h, w, 4), (0.1, 0.5, 0.8, 0.5), dtype=np.float32)
        z_a = np.full((h, w), 10.0, dtype=np.float32)
        z_a[:, :12] = 2.0
        z_b = np.full((h, w), 5.0, dtype=np.float32)
        mv = np.zeros((h, w, 2), dtype=np.float32)
        mv[..., 0] = 3.0
        id_buf = np.ones((h, w), dtype=np.int32)
        id_buf[:, 12:] = 2

        with tempfile.TemporaryDirectory() as td:
            with Scene(td) as sc:
                comp = sc.compositor
                a = comp.render_layer("a", data=img_a)
                b = comp.render_layer("b", data=img_b)
                za = comp.render_layer("za", data=z_a)
                zb = comp.render_layer("zb", data=z_b)
                mvn = comp.render_layer("mv", data=mv)
                idn = comp.render_layer("ids", data=id_buf)

                # 15.03 Alpha Over
                ao = comp.alpha_over(a, b).evaluate()
                self.assertEqual(ao.shape, (h, w, 4))
                self.assertAlmostEqual(float(ao[0, 0, 2]), 0.5 * 0.8 + 0.5 * 0.1, places=3)

                # 15.04 Mix modes
                for mode in ("mix", "add", "subtract", "multiply", "screen", "overlay", "darken", "lighten", "divide", "difference"):
                    res = comp.mix(a, b, factor=0.5, mode=mode).evaluate()
                    self.assertTrue(np.isfinite(res).all())

                # 15.05 Color Balance
                cb = comp.color_balance(a, lift=(1.1, 1.0, 0.9), gamma=(1.0, 1.0, 1.0), gain=(2.0, 1.0, 1.0)).evaluate()
                self.assertGreater(float(cb[0, 0, 0]), float(img_a[0, 0, 0]))

                # 15.06 RGB Curves
                cv = comp.rgb_curves(a, master=[(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)]).evaluate()
                self.assertGreater(float(cv[0, 0, 1]), float(img_a[0, 0, 1]))

                # 15.07 HSV
                hs = comp.hue_saturation(a, hue=0.33, saturation=1.0, value=1.2).evaluate()
                self.assertTrue(np.isfinite(hs).all())

                # 15.08 Exposure
                ex1 = comp.exposure(a, stops=1.0).evaluate()
                self.assertAlmostEqual(float(ex1[0, 0, 0]), float(img_a[0, 0, 0]) * 2.0, places=3)

                # 15.09 Glare (streaks) & 15.10 Bloom
                gl = comp.glare(a, threshold=1.5, mode="streaks", streaks=4, size=3.0).evaluate()
                bl = comp.bloom(a, threshold=1.5, intensity=0.8, radius=3.0).evaluate()
                self.assertGreater(float(gl[12, 4, 0]), float(img_a[12, 4, 0]))
                self.assertGreater(float(bl[7, 12, 0]), float(img_a[7, 12, 0]))

                # 15.11 Lens Distortion & 15.12 Chromatic Aberration
                ld = comp.lens_distortion(a, k1=0.2, k2=0.05).evaluate()
                ca = comp.chromatic_aberration(a, dispersion=0.08).evaluate()
                self.assertEqual(ld.shape, (h, w, 4))
                self.assertFalse(np.allclose(ca[..., 0], ca[..., 2]))

                # 15.13 DOF & 15.14 Vector Blur & 15.15 Defocus
                dof = comp.depth_of_field(a, za, focus_distance=2.0, aperture=2.0, max_blur=4.0).evaluate()
                vb = comp.vector_blur(a, mvn, samples=6, scale=1.0).evaluate()
                df_d = comp.defocus(a, radius=2.0, shape="disk").evaluate()
                df_h = comp.defocus(a, radius=2.0, shape="hex").evaluate()
                for arr in (dof, vb, df_d, df_h):
                    self.assertTrue(np.isfinite(arr).all())

                # 15.16 Denoise & 15.20 Bilateral Blur
                noisy = img_a.copy()
                rng = np.random.default_rng(7)
                noisy[..., :3] += rng.normal(0.0, 0.08, (h, w, 3)).astype(np.float32)
                nn = comp.render_layer("noisy", data=noisy)
                dn = comp.denoise(nn, strength=1.2).evaluate()
                bb = comp.bilateral_blur(nn, sigma_spatial=2.0, sigma_range=0.2).evaluate()
                self.assertLess(float(np.std(dn[:6, :6, 0])), float(np.std(noisy[:6, :6, 0])))
                self.assertLess(float(np.std(bb[:6, :6, 0])), float(np.std(noisy[:6, :6, 0])))

                # 15.17 Cryptomatte (A3CR binary)
                cpath = Path(td) / "crypto.bin"
                cpath.write_bytes(_make_test_a3cr(8, 8))
                cm = comp.cryptomatte_select(cpath, ids=[42]).evaluate()
                self.assertAlmostEqual(float(cm[0, 0]), 0.8, places=4)
                self.assertAlmostEqual(float(cm[3, 3]), 1.0, places=4)
                self.assertAlmostEqual(float(cm[0, 7]), 0.0, places=4)

                # 15.18 ID Mask & 15.19 Dilate/Erode
                im_n = comp.id_mask(idn, target_id=2, anti_alias=False)
                im = im_n.evaluate()
                self.assertEqual(float(im[0, 0]), 0.0)
                self.assertEqual(float(im[0, 20]), 1.0)
                dil = comp.dilate_erode(im_n, distance=2).evaluate()
                ero = comp.dilate_erode(im_n, distance=-2).evaluate()
                self.assertGreater(float(dil.sum()), float(im.sum()))
                self.assertLess(float(ero.sum()), float(im.sum()))

                # 15.21 Z Combine
                zc = comp.z_combine(a, za, b, zb, anti_alias=False).evaluate()
                self.assertAlmostEqual(float(zc[0, 0, 0]), float(img_a[0, 0, 0]), places=4)  # z_a=2 < z_b=5
                self.assertAlmostEqual(float(zc[0, 20, 1]), float(img_b[0, 20, 1]), places=4)  # z_b=5 < z_a=10

                # 15.22 PNG Output & 15.23 Sequence
                png_res = comp.output(a, "frame.png")
                self.assertTrue(Path(png_res["path"]).is_file())
                seq_g = CompositorGraph()
                inp = seq_g.add_node("render_layer", [], pass_name="beauty")
                exp = seq_g.add_node("exposure", [inp], stops=0.0)
                from agent3d.compositor import CompositorNamespace

                seq_ns = CompositorNamespace(sc, seq_g)
                seq_res = seq_ns.render_sequence(
                    range(1, 4),
                    "seq/frame_{frame:03d}.png",
                    target=exp,
                    frame_provider=lambda fr: {"beauty": np.full((8, 8, 4), fr * 0.25, dtype=np.float32)},
                )
                self.assertEqual(len(seq_res), 3)
                self.assertGreater(seq_res[2]["mean"], seq_res[0]["mean"])

                # Serialization & Transaction / Discovery / Code Mode
                g_rt = CompositorGraph.from_dict(comp.to_dict())
                self.assertEqual(len(g_rt.nodes), len(comp.graph.nodes))
                with sc.transaction(name="comp_tx", dry_run=True) as tx:
                    self.assertIs(tx.compositor, sc.compositor)
                self.assertEqual(sc.api_version, API_VERSION)
                self.assertEqual(__version__, API_VERSION)
                self.assertEqual(sc.schema("scene.compositor")["type"], "object")
                cm_out = run_code_snippet(td, "result = len(scene.jobs.list_remote_nodes())")
                self.assertGreaterEqual(cm_out["result"], 1)


class TestV31AsyncRemoteJobs(unittest.TestCase):
    def test_limits_restart_recovery_previews_notifications_and_remote_nodes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jm = JobManager(root)
            try:
                # 29.11 ResourceLimits validation
                with self.assertRaises(Agent3DError):
                    ResourceLimits(max_cpu_threads=0)
                lim = ResourceLimits(max_cpu_threads=2, max_gpu_memory_mb=4096, max_ram_mb=8192)

                # 29.14 Completion notification callback
                notified: list[dict] = []
                jm.on_complete(lambda ev: notified.append(ev))

                # 29.13 Intermediate preview
                def _work(rec):
                    arr = np.full((16, 16, 3), 180, dtype=np.uint8)
                    jm.update_preview(rec.job_id, arr)
                    rec.progress = 0.5
                    return {"ok": True}

                h = jm.submit("custom_fn", priority=10, fn=_work, limits=lim)
                res = h.result(timeout=5.0)
                self.assertEqual(res, {"ok": True})
                self.assertTrue(h.preview()["exists"])
                self.assertEqual(h.status()["limits"]["max_cpu_threads"], 2)
                self.assertEqual(len(notified), 1)
                self.assertEqual(notified[0]["job_id"], h.job_id)
                self.assertGreaterEqual(len(jm.notifications()), 1)

                # 29.15 Remote compute node (default colab-l4 offline -> E_BACKEND_UNAVAILABLE)
                nodes = jm.list_remote_nodes()
                self.assertTrue(any(n["name"] == "colab-l4" and n["gpu"] == "NVIDIA L4" for n in nodes))
                h_off = jm.submit("render_photo", node="colab-l4")
                with self.assertRaises(Agent3DError):
                    h_off.result(timeout=5.0)

                # Register online mock executor for Colab L4
                seen_hints: dict = {}

                def _colab_exec(rec, env_hints):
                    seen_hints.update(env_hints)
                    return {"backend": "colab-l4", "action": rec.action}

                jm.register_remote_node(
                    RemoteNode(name="colab-l4", transport="colab-mcp", gpu="NVIDIA L4", vram_gb=24.0, status="online", executor=_colab_exec)
                )
                h_rem = jm.submit("render_photo", node="colab-l4", limits=lim)
                rem_res = h_rem.result(timeout=5.0)
                self.assertEqual(rem_res["backend"], "colab-l4")
                self.assertEqual(seen_hints.get("OMP_NUM_THREADS"), "2")
                self.assertEqual(seen_hints.get("AGENT3D_MAX_GPU_MEM_MB"), "4096")
            finally:
                jm.close()

            # 29.12 Restart recovery: seed a persisted queued 'catalog' job and open a fresh JobManager
            jdir = root / ".agent3d" / "jobs"
            jdir.mkdir(parents=True, exist_ok=True)
            persisted_job = {
                "job_id": "job_restart01",
                "action": "catalog",
                "data": {},
                "priority": 5,
                "status": "running",
                "progress": 0.25,
                "message": "Simulated crash",
                "created_at": time.time(),
                "logs": ["[00:00:00] Before restart"],
            }
            (jdir / "job_restart01.json").write_text(json.dumps(persisted_job), encoding="utf-8")

            jm2 = JobManager(root, auto_resume=True)
            try:
                res2 = jm2.result("job_restart01", timeout=10.0)
                self.assertIn("materials", res2)
                st2 = jm2.status("job_restart01")
                self.assertEqual(st2["status"], "completed")
                self.assertTrue(st2["resumed_from_restart"])
            finally:
                jm2.close()


if __name__ == "__main__":
    unittest.main()
