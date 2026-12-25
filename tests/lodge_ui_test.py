"""Check lake reflections, camera shortcuts and project switching in Chromium."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from agent3d import DEMOS


def run():
    root = DEMOS / "lodge"
    base = len(json.loads((root / "assembly.json").read_text()))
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
                str(DEMOS / "valley"),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            url = server.stdout.readline().strip()
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    args=["--enable-unsafe-swiftshader", "--use-angle=gl", "--enable-gpu"]
                )
                page = browser.new_page(viewport={"width": 1500, "height": 960})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                page.goto(url)
                page.wait_for_selector("#lodgeViews")
                assert page.inner_text("#rev") == f"v{base}"
                frames = []
                for camera in ("deck", "dock", "lake"):
                    page.click("#" + camera)
                    frames.append(
                        page.locator("canvas").screenshot(path=str(Path(td) / (camera + ".png")))
                    )
                assert len(set(frames)) == 3
                with page.expect_popup() as popup:
                    page.click("#lodgeViews a")
                comparison = popup.value
                comparison.wait_for_selector("figure")
                assert comparison.input_value("#a") == "cycles"
                assert comparison.input_value("#b") == "v4"
                for view in ("lake", "deck", "dock"):
                    comparison.click(f'[data-view="{view}"]')
                    comparison.wait_for_function(
                        "document.querySelector('#right').naturalWidth === 1920"
                    )
                    assert comparison.get_attribute("#right", "src") == f"lodge_v4_{view}.png"
                comparison.select_option("#a", "agent3d")
                comparison.select_option("#b", "optics")
                comparison.wait_for_function(
                    "[...document.images].every(img => img.complete && img.naturalWidth === 1920)"
                )
                slider = comparison.get_by_role("slider")
                slider.press("ArrowRight")
                assert slider.input_value() == "51"
                comparison.close()
                with page.expect_response(
                    lambda r: r.url.endswith("/edit") and r.request.method == "POST",
                    timeout=630000,
                ) as pending:
                    page.click("#photoBtn")
                response = pending.value
                assert response.ok, response.text()
                photo = response.json()
                assert photo["size"] == "1920x1200" and photo["spp"] >= 32
                page.wait_for_function(
                    'document.querySelector("#light").open && document.querySelector("#full").naturalWidth === 1920'
                )
                page.screenshot(path=str(Path(td) / "photo.png"))
                page.click("#closeLight")
                page.select_option("#projects", "valley")
                page.wait_for_function('clipSelect.value === "valley" && scrub.valueAsNumber > 0')
                assert not page.is_visible("#lodgeViews")
                page.select_option("#projects", "lodge")
                page.wait_for_selector("#lodgeViews")
                assert page.is_hidden("#timeline")
                assert not errors, errors
                browser.close()
        finally:
            server.terminate()
            server.wait(timeout=10)
    print("PASS lodge cameras, comparison, photo and return from animated valley")


if __name__ == "__main__":
    run()
