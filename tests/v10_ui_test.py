"""Playwright E2E test for Agent3D 1.0: hybrid Blender stage, Shape Keys, UV, Edit/Sculpt, and OBJ import."""

import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

from playwright.async_api import async_playwright

from agent3d import DEMOS, HERE

SAMPLE_OBJ = """v -0.1 -0.1 0.0
v  0.1 -0.1 0.0
v  0.1  0.1 0.0
v -0.1  0.1 0.0
v -0.1 -0.1 0.2
v  0.1 -0.1 0.2
v  0.1  0.1 0.2
v -0.1  0.1 0.2
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
"""


async def run():
    with tempfile.TemporaryDirectory() as td:
        phys_copy = Path(td) / "physics"
        shutil.copytree(DEMOS / "physics", phys_copy)
        obj_file = Path(td) / "uploaded_cube.obj"
        obj_file.write_text(SAMPLE_OBJ)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m", "agent3d.studio",
            "--no-browser",
            "--workspace",
            td,
            "--port",
            "0",
            str(phys_copy),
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

                base = len(json.loads((phys_copy / "assembly.json").read_text()))
                await wait_rev(base)
                await p.wait_for_selector("#timeline:not([hidden])")
                await p.click("#playBtn")
                await p.locator("#scrub").fill("0.8")
                await p.locator("#scrub").dispatch_event("input")
                print("PASS baked Rigid Body + Cloth timeline playback")

                # Select sculpt_orb and test live Shape Key sliders.
                await p.click('[data-id="sculpt_orb"]')
                await p.wait_for_selector('input[data-morph="Expand"]')
                await p.locator('input[data-morph="Expand"]').fill("0.85")
                await p.locator('input[data-morph="Expand"]').dispatch_event("input")
                await p.wait_for_timeout(300)
                await p.screenshot(path=str(Path(td) / "v10.png"))
                print("PASS Shape Key live morph slider")

                # Re-run UV unwrap via button (base + 1).
                await p.click("#applyUv")
                await wait_rev(base + 1)
                print(f"PASS UV unwrap -> v{base + 1}")

                # Apply Sculpt brush via button (base + 2).
                await p.click("#applyBlenderEdit")
                await wait_rev(base + 2)
                print(f"PASS Sculpt -> v{base + 2}")

                # Import external OBJ mesh file via header button (base + 3).
                await p.set_input_files("#importFile", str(obj_file))
                await wait_rev(base + 3)
                await p.wait_for_selector('[data-id="uploaded_cube"]')
                print(f"PASS external OBJ import -> v{base + 3}")

                # Edit color + save on imported mesh (base + 4), then delete it (base + 5).
                await p.click('[data-id="uploaded_cube"]')
                await p.locator("input[type=color]").fill("#ff6622")
                await p.click("#save")
                await wait_rev(base + 4)
                print(f"PASS imported mesh edit & save -> v{base + 4}")

                p.on("dialog", lambda d: asyncio.create_task(d.accept()))
                await p.click("#remove")
                await wait_rev(base + 5)
                assert await p.locator('[data-id="uploaded_cube"]').count() == 0
                print(f"PASS imported mesh delete -> v{base + 5}")

                assert not errors, errors
                await browser.close()
                print("PASS v10_ui_test")
        finally:
            proc.send_signal(2)
            await asyncio.wait_for(proc.wait(), 10)


if __name__ == "__main__":
    asyncio.run(run())
