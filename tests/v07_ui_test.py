"""Playwright E2E test for Agent3D 0.7: multi-view, discrepancy overlays, and region edits."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

from playwright.async_api import async_playwright

from agent3d import DEMOS, HERE


async def run():
    with tempfile.TemporaryDirectory() as td:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m", "agent3d.studio",
            "--no-browser",
            "--workspace",
            td,
            "--port",
            "0",
            str(DEMOS / "joint"),
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            url = (await proc.stdout.readline()).decode().strip()
            async with async_playwright() as pw:
                browser = await pw.chromium.launch(
                    args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
                )
                p = await browser.new_page(viewport={"width": 1450, "height": 930})
                p.set_default_timeout(39000)
                errors = []
                p.on("pageerror", lambda e: errors.append(str(e)))
                p.on(
                    "dialog",
                    lambda d: asyncio.create_task(
                        d.accept("v07demo" if d.type == "prompt" else None)
                    ),
                )
                await p.goto(url)

                async def wait_rev(n):
                    await p.wait_for_function(
                        f'document.querySelector("#rev").textContent==="v{n}" && !document.querySelector("#loading").textContent'
                    )

                base = len(json.loads((DEMOS / "joint" / "assembly.json").read_text()))
                await wait_rev(base)
                await p.click("#new")
                await wait_rev(1)

                # 1. Load 3-view bracket sample and inspect discrepancies against starter block.
                await p.click("#settings")
                await p.click("#sampleMulti")
                await p.wait_for_selector("#thumb-front:not([hidden])")
                await p.wait_for_selector("#thumb-side:not([hidden])")
                await p.wait_for_selector("#thumb-top:not([hidden])")
                await p.click("#done")
                await p.wait_for_selector("#diffBtn:not([hidden])")
                await p.click("#diffBtn")
                await p.wait_for_selector("#strip:not([hidden]) button.diff-tag")
                diff_text = await p.inner_text("#events")
                assert "Сверка" in diff_text and "Совпадение" in diff_text, diff_text
                print("PASS diff check on starter block")

                # 2. Run offline multi-view reconstruction and accept into v2.
                await p.click("#send")
                await p.wait_for_selector("#decision:not([hidden])")
                await p.wait_for_timeout(600)
                ev = await p.inner_text("#events")
                assert "Совпадение по 3 видам:" in ev, ev
                assert await p.locator("#strip button.diff-tag").count() == 3
                await p.click("#accept")
                await wait_rev(2)
                print("PASS multiview reconstruction + accept")

                # 3. Apply a local region edit (cut_hole on bottom solid base face) into v3.
                await p.wait_for_selector('[data-id="body"]')
                await p.click('[data-id="body"]')
                await p.click("#region")
                await p.locator("#props label").filter(has_text="Грань").locator("select").select_option("bottom")
                await p.click("#applyRegion")
                await wait_rev(3)
                hist = json.loads((Path(td) / "v07demo" / "assembly.json").read_text())
                assert hist[-1]["action"] == "region"
                assert hist[-1]["geometry"]["body"]["volume"] < hist[-2]["geometry"]["body"]["volume"]
                assert await p.locator(".ops-list .op-item").count() >= 2
                print("PASS region edit + ops stack")

                # Re-run diff on reconstructed bracket and capture screenshot.
                await p.click("#diffBtn")
                await p.wait_for_selector("#strip:not([hidden]) button.diff-tag")
                await p.wait_for_timeout(500)
                await p.screenshot(path=str(Path(td) / "v07.png"))
                assert not errors, errors
                await browser.close()
                print("PASS v07_ui_test")
        finally:
            proc.send_signal(2)
            await asyncio.wait_for(proc.wait(), 10)


if __name__ == "__main__":
    asyncio.run(run())
