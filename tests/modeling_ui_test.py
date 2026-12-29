"""Edit a modifier and a procedural material in a disposable Studio project."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from agent3d.sdk import Scene


def run():
    with tempfile.TemporaryDirectory() as td, sync_playwright() as pw:
        project = Path(td) / "test"
        project.mkdir()
        with Scene(project) as scene:
            scene.apply(
                {
                    "mode": "solid",
                    "objects": {"block": {"shape": ["box", 1, 1, 1], "at": [0, 0, 0]}},
                }
            )
        path = project / "assembly.json"
        base = len(json.loads(path.read_text()))
        proc = subprocess.Popen(
            [sys.executable, "-m", "agent3d.studio", "--no-browser", "--port", "0", str(project)],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            url = proc.stdout.readline().strip()
            browser = pw.chromium.launch(
                args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
            )
            page = browser.new_page(viewport={"width": 1400, "height": 920})
            page.set_default_timeout(15000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)

            def wait(n):
                page.wait_for_function(
                    f'document.querySelector("#rev").textContent==="v{base + n}" && !document.querySelector("#loading").textContent'
                )

            wait(0)
            page.get_by_text("+ Добавить модификатор", exact=True).click()
            page.locator("details:visible button:visible").filter(
                has_text="Применить"
            ).first.click()
            wait(1)
            page.get_by_text("Создать граф", exact=True).click()
            page.get_by_text("finish · principled", exact=True).click()
            page.get_by_label("Связь finish.sheen", exact=True).select_option("n")
            page.get_by_label("finish.anisotropy", exact=True).fill("0.4")
            page.get_by_text("Применить граф", exact=True).click()
            wait(2)
            page.locator(".recipe-row").first.scroll_into_view_if_needed()
            page.screenshot(path=str(Path(td) / "screen.png"))
            page.locator(".recipe-row button").first.click()
            wait(3)
            doc = json.loads(path.read_text())[-1]["spec"]
            assert not doc["modifiers"]["block"][0]["enabled"]
            assert doc["shader_nodes"]["block"]["output"] == "finish"
            finish = doc["shader_nodes"]["block"]["nodes"]["finish"]
            assert finish["sheen"] == "n" and finish["anisotropy"] == 0.4
            page.locator("#photoBackend").select_option("gpu")
            assert not errors, errors
            browser.close()
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    run()
