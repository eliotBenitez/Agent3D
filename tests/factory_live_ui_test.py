"""Real browser exercise of the MuJoCo controls and return to clip playback."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from agent3d import DEMOS


def run():
    root = DEMOS / "factory"
    manifest = (root / "assembly.json").read_bytes()
    base = len(json.loads(manifest))
    with tempfile.TemporaryDirectory() as td:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "agent3d.studio",
                "--no-browser",
                "--port",
                "0",
                "--workspace",
                td,
                str(root),
                str(DEMOS / "joint"),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            url = server.stdout.readline().strip()
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    args=["--enable-unsafe-swiftshader", "--enable-gpu", "--use-angle=gl"]
                )
                p = browser.new_page(viewport={"width": 1500, "height": 930})
                p.set_default_timeout(45000)
                errors = []
                p.on("pageerror", lambda e: errors.append(str(e)))
                p.goto(url)
                p.wait_for_selector("#simStart")
                assert p.inner_text("#rev") == f"v{base}"
                p.click("#simStart")
                p.wait_for_function("simProgress.value > 300")
                p.click("#simPlay")
                p.wait_for_selector("#simStep:enabled")
                position = p.eval_on_selector("#simProgress", "e => e.value")
                p.click("#simStep")
                p.wait_for_function("n => simProgress.value === n + 24", arg=position)
                p.fill("#simImpulse", "10")
                p.click("#simPush")
                p.wait_for_function("n => simProgress.value === n + 48", arg=position)
                p.select_option("#simSpeed", "2")
                p.select_option("#obstacle", "pallet")
                p.wait_for_function("simState.textContent === 'Заклинивание'")
                assert "Конвейер" in p.inner_text("#simStatus")
                assert (
                    p.eval_on_selector('#simDrives progress[aria-label="Конвейер"]', "e => e.value") == 1
                )
                assert p.is_disabled("#simStep")
                p.select_option("#scenario", "slip")
                assert p.input_value("#obstacle") == ""
                p.wait_for_function(
                    "simState.textContent === 'Падение' || simState.textContent === 'Сбой сборки'"
                )
                p.select_option("#scenario", "standard")
                p.wait_for_function("simProgress.value < 1000")
                p.wait_for_function("simProgress.value >= 576")
                p.locator("#drag").fill("25")
                assert p.input_value("#scenario") == "custom"
                p.locator("#drag").fill("0")
                p.locator("#gravity").fill("3.7")
                assert p.input_value("#scenario") == "custom"
                assert p.eval_on_selector("#simProgress", "e => e.value") >= 576
                p.locator("#gravity").fill("9.81")
                p.click("#simReset")
                p.wait_for_function("simProgress.value < 576")
                p.wait_for_function("simProgress.value >= 7500")
                p.screenshot(path=str(Path(td) / "walking.png"))
                p.wait_for_function("simState.textContent === 'Цикл завершён'")
                p.click("#simExit")
                p.wait_for_selector("#simStart:enabled")
                assert p.input_value("#clipSelect") == "contacts"
                p.select_option("#projects", "joint")
                p.wait_for_function("!loading.textContent && timeline.hidden")
                assert not p.is_visible("#simStart")
                assert not errors, errors
                browser.close()
        finally:
            server.terminate()
            server.wait(timeout=10)
    assert (root / "assembly.json").read_bytes() == manifest
    print("PASS live factory controls, failure, recovery, normal cycle and exit")


if __name__ == "__main__":
    run()
