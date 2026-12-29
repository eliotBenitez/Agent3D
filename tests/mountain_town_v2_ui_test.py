"""Playwright E2E test for Mountain Town 2 in Studio (Stage G).

Tests:
- Loading a temporary copy of Mountain Town 2 (never mutating projects/mountain_town_v2)
- Switching weather via Studio API (`dry_day` -> `dry_day` -> `rainy_dusk`) and verifying idempotent lamp power
- Running `validate_scene` via Studio API and verifying `ok: true`
- Reloading the page and verifying revision persistence
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    src_proj = ROOT / "projects" / "mountain_town_v2"
    if not (src_proj / "assembly.json").is_file():
        print("SKIP: projects/mountain_town_v2 not built yet")
        return

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        # Copy only assembly.json, latest GLB, stats.json, textures, assets into temp workspace
        dst_proj = tmp_root / "mt2_test"
        shutil.copytree(src_proj, dst_proj)

        port = _free_port()
        proc = subprocess.Popen(
            [sys.executable, "-m", "agent3d.studio", "--workspace", str(tmp_root), "--port", str(port), "--no-browser"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        base_url = f"http://127.0.0.1:{port}"
        try:
            # Wait for server ready
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"{base_url}/", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.25)
            else:
                proc.terminate()
                err = proc.stderr.read().decode(errors="replace")
                raise RuntimeError(f"Studio failed to start:\n{err[-800:]}")

            # Verify initial history & validate_scene
            with urllib.request.urlopen(f"{base_url}/api/mt2_test/history") as r:
                hist0 = json.loads(r.read())
            rev0 = len(hist0)
            init_lamp_p = next(lt["power"] for lt in hist0[-1]["spec"]["scene"]["lights"] if lt.get("kind") == "point")

            def post_api(action: str, expected: int, data: dict | None = None) -> dict:
                payload = json.dumps({"action": action, "expected": expected, "data": data or {}}).encode()
                req = urllib.request.Request(
                    f"{base_url}/api/mt2_test/edit",
                    data=payload,
                    headers={"Content-Type": "application/json", "X-Agent3D": "studio"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read())

            val = post_api("validate_scene", rev0)
            assert val["ok"], f"validate_scene failed: {val}"

            # Idempotent weather check: dry_day -> dry_day -> rainy_dusk
            w1 = post_api("set_weather", rev0, {"preset": "dry_day"})
            w2 = post_api("set_weather", rev0 + 1, {"preset": "dry_day"})
            w3 = post_api("set_weather", rev0 + 2, {"preset": "rainy_dusk"})
            with urllib.request.urlopen(f"{base_url}/api/mt2_test/history") as r:
                hist_after = json.loads(r.read())
            final_lamp_p = next(lt["power"] for lt in hist_after[-1]["spec"]["scene"]["lights"] if lt.get("kind") == "point")
            assert abs(final_lamp_p - init_lamp_p) < 0.01, f"Lamp power drifted! {init_lamp_p} -> {final_lamp_p}"
            assert w1["weather"]["preset"] == "dry_day" and w2["weather"]["preset"] == "dry_day" and w3["weather"]["preset"] == "rainy_dusk"

            # Open Studio UI in Playwright and run FULL user journey through real UI controls (G05)!
            console_errors: list[str] = []
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={"width": 1280, "height": 800})
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("response", lambda r: console_errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
                page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_selector("#projects", timeout=15000)
                page.select_option("#projects", "mt2_test")
                page.wait_for_selector("#townWeather", timeout=60000)
                page.wait_for_selector("#townCamera", timeout=15000)
                page.wait_for_selector("#webglLightBudget", timeout=15000)

                # 1. Switch cameras via UI and verify REAL camera pose matches spec!
                cams = hist0[-1]["spec"]["scene"]["cameras"]
                page.select_option("#townCamera", "bridge")
                page.wait_for_timeout(300)
                pose_bridge = page.evaluate("() => window.__agent3dGetCameraPose()")
                for axis in range(3):
                    assert abs(pose_bridge["at"][axis] - cams["bridge"]["at"][axis]) < 0.05, (
                        f"bridge at[{axis}] mismatch: {pose_bridge['at']} vs {cams['bridge']['at']}"
                    )
                    assert abs(pose_bridge["look"][axis] - cams["bridge"]["look"][axis]) < 0.05, (
                        f"bridge look[{axis}] mismatch: {pose_bridge['look']} vs {cams['bridge']['look']}"
                    )
                second_cam = "interior_cafe" if "interior_cafe" in cams else next(k for k in cams if k != "bridge")
                page.select_option("#townCamera", second_cam)
                page.wait_for_timeout(300)
                pose_second = page.evaluate("() => window.__agent3dGetCameraPose()")
                for axis in range(3):
                    assert abs(pose_second["at"][axis] - cams[second_cam]["at"][axis]) < 0.05, (
                        f"{second_cam} at[{axis}] mismatch: {pose_second['at']} vs {cams[second_cam]['at']}"
                    )
                    assert abs(pose_second["look"][axis] - cams[second_cam]["look"][axis]) < 0.05, (
                        f"{second_cam} look[{axis}] mismatch: {pose_second['look']} vs {cams[second_cam]['look']}"
                    )
                assert pose_bridge["at"] != pose_second["at"], "Camera pose did not change when switching cameras"

                # 2. Switch weather via UI (rainy_dusk -> dry_day) and verify revision increments
                rev_before_ui = len(json.loads(urllib.request.urlopen(f"{base_url}/api/mt2_test/history").read()))
                page.select_option("#townWeather", "dry_day")
                page.wait_for_function(
                    f"async () => (await (await fetch('/api/mt2_test/history')).json()).length > {rev_before_ui}",
                    timeout=30000,
                )
                page.wait_for_function(
                    "() => (document.querySelector('#notice')?.textContent || '').includes('Погода применена:')",
                    timeout=30000,
                )

                # 3. Click Diagnostics button in UI (runs volumetric OBB-SAT + footing check)
                page.click("#townValidate")
                page.wait_for_function(
                    "() => (document.querySelector('#notice')?.textContent || '').includes('Валидация:')",
                    timeout=30000,
                )
                notice_txt = page.locator("#notice").text_content() or ""
                assert "Валидация:" in notice_txt, f"Expected validation notice, got: {notice_txt!r}"
                assert "OK" in notice_txt, f"Expected OK validation notice, got: {notice_txt!r}"

                # 4. Change quality preset via UI and verify Undo + Redo buttons work reliably
                page.select_option("#townQuality", "4")
                page.wait_for_timeout(200)
                rev_before_undo = len(json.loads(urllib.request.urlopen(f"{base_url}/api/mt2_test/history").read()))
                page.click("#townUndo")
                page.wait_for_function(
                    f"async () => (await (await fetch('/api/mt2_test/history')).json()).length > {rev_before_undo}",
                    timeout=30000,
                )
                page.wait_for_function(
                    "() => !document.querySelector('#townRedo')?.disabled",
                    timeout=15000,
                )
                rev_before_redo = len(json.loads(urllib.request.urlopen(f"{base_url}/api/mt2_test/history").read()))
                page.click("#townRedo")
                page.wait_for_function(
                    f"async () => (await (await fetch('/api/mt2_test/history')).json()).length > {rev_before_redo}",
                    timeout=30000,
                )
                page.wait_for_function(
                    "() => (document.querySelector('#notice')?.textContent || '').includes('Повтор версии')",
                    timeout=15000,
                )

                # 4b. Verify all 10 diagnostic layers (incl. lod, motion, spp, history_confidence) + real in-flight cancel
                page.wait_for_selector("#townCancel", timeout=10000)
                diag_opts = page.eval_on_selector_all("#townDiagLayer option", "els => els.map(e => e.value)")
                for req_layer in ("albedo", "normal", "depth", "primitive", "variance", "lod", "motion", "spp", "history_confidence", "beauty"):
                    assert req_layer in diag_opts, f"Missing diagnostic layer {req_layer!r} in {diag_opts}"
                rev_before_cancel = len(json.loads(urllib.request.urlopen(f"{base_url}/api/mt2_test/history").read()))
                page.select_option("#townDiagLayer", "albedo")
                page.click("#townDiagRender")
                # Wait until cancel button becomes enabled (real op running) and click it!
                page.wait_for_function("() => !document.querySelector('#townCancel')?.disabled", timeout=10000)
                page.click("#townCancel")
                page.wait_for_function(
                    "() => (document.querySelector('#notice')?.textContent || '').includes('Операция отменена')",
                    timeout=15000,
                )
                rev_after_cancel = len(json.loads(urllib.request.urlopen(f"{base_url}/api/mt2_test/history").read()))
                assert rev_after_cancel == rev_before_cancel, f"Cancelled op created revision: {rev_before_cancel} -> {rev_after_cancel}"

                # Real completed diagnostic render (lod layer)
                page.select_option("#townDiagLayer", "lod")
                page.click("#townDiagRender")
                page.wait_for_selector("#diagPreviewImg", timeout=60000)
                page.wait_for_function(
                    "() => { const im = document.querySelector('#diagPreviewImg'); return im && im.complete && im.naturalWidth > 0; }",
                    timeout=15000,
                )
                page.wait_for_function(
                    "() => (document.querySelector('#notice')?.textContent || '').includes('Слой lod готов')",
                    timeout=60000,
                )

                # Capture persisted revision & weather before real server restart
                hist_pre_restart = json.loads(urllib.request.urlopen(f"{base_url}/api/mt2_test/history").read())
                rev_pre_restart = len(hist_pre_restart)
                weather_pre_restart = hist_pre_restart[-1]["spec"]["scene"]["weather"]
                browser.close()

            # 5. REAL Studio process restart and state verification
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

            port2 = _free_port()
            proc = subprocess.Popen(
                [sys.executable, "-m", "agent3d.studio", "--workspace", str(tmp_root), "--port", str(port2), "--no-browser"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            base_url2 = f"http://127.0.0.1:{port2}"
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"{base_url2}/", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Studio failed to restart")

            hist_post_restart = json.loads(urllib.request.urlopen(f"{base_url2}/api/mt2_test/history").read())
            assert len(hist_post_restart) == rev_pre_restart, f"Revision mismatch after restart: {len(hist_post_restart)} != {rev_pre_restart}"
            assert hist_post_restart[-1]["spec"]["scene"]["weather"] == weather_pre_restart
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={"width": 1280, "height": 800})
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("response", lambda r: console_errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
                page.goto(base_url2, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_selector("#projects", timeout=15000)
                page.select_option("#projects", "mt2_test")
                page.wait_for_selector("#townWeather", timeout=60000)
                page.wait_for_selector("#townWind", timeout=15000)
                assert page.locator("canvas").count() >= 1, "Missing WebGL canvas after server restart"
                browser.close()

            assert not console_errors, f"Browser console errors: {console_errors}"
            print(f"PASS: mountain_town_v2 Studio UI (camera, weather, wind, validate, quality, undo/redo, real cancel, 10 diag layers, real server restart, 0 console errors; lamp {init_lamp_p}->{final_lamp_p})")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
