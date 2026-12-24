"""Playwright E2E test for Agent3D 0.9: PBR materials, lighting presets, and path-traced photo render."""

import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

from playwright.async_api import async_playwright

from agent3d import DEMOS, HERE


async def run():
    with tempfile.TemporaryDirectory() as td:
        showcase_copy = Path(td) / "showcase"
        shutil.copytree(DEMOS / "showcase", showcase_copy)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m", "agent3d.studio",
            "--no-browser",
            "--workspace",
            td,
            "--port",
            "0",
            str(showcase_copy),
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            url = (await proc.stdout.readline()).decode().strip()
            async with async_playwright() as pw:
                browser = await pw.chromium.launch(
                    args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
                )
                p = await browser.new_page(viewport={"width": 1450, "height": 930})
                p.set_default_timeout(45000)
                errors = []
                p.on("pageerror", lambda e: errors.append(str(e)))
                await p.goto(url)

                async def wait_rev(n):
                    await p.wait_for_function(
                        f'document.querySelector("#rev").textContent==="v{n}" && !document.querySelector("#loading").textContent'
                    )

                base = len(json.loads((showcase_copy / "assembly.json").read_text()))
                await wait_rev(base)
                await p.wait_for_selector('[data-id="orb"]')
                await p.click('[data-id="orb"]')
                await p.locator("#props label").filter(has_text="Пресет").locator("select").select_option("gold")
                await p.click("#applyMat")
                await wait_rev(base + 1)
                hist2 = json.loads((showcase_copy / "assembly.json").read_text())
                assert hist2[-1]["spec"]["objects"]["orb"]["material"]["preset"] == "gold"
                print(f"PASS material preset -> gold (v{base + 1})")

                # Switch lighting preset to sunset (base + 2).
                await p.locator("#props label").filter(has_text="Свет").locator("select").select_option("sunset")
                await p.click("#applyLight")
                await wait_rev(base + 2)
                hist3 = json.loads((showcase_copy / "assembly.json").read_text())
                assert "physical" in hist3[-1]["spec"]["scene"]["world"]
                print(f"PASS lighting preset -> sunset (v{base + 2})")

                # Trigger path-traced photo render from header button.
                await p.click("#photoBtn")
                await p.wait_for_selector("#light[open] #downloadLight:not([hidden])")
                await p.wait_for_function(
                    'document.querySelector("#full").complete && document.querySelector("#full").naturalWidth >= 400'
                )
                await p.screenshot(path=str(Path(td) / "v09.png"))
                await p.click("#closeLight")
                assert not errors, errors
                await browser.close()
                print("PASS photo render + download link")
                print("PASS v09_ui_test")
        finally:
            proc.send_signal(2)
            await asyncio.wait_for(proc.wait(), 10)


if __name__ == "__main__":
    asyncio.run(run())
