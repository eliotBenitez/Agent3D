"""Playwright E2E test for Agent3D 0.8: timeline playback, clips, skeleton helper, and GIF export."""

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
            str(DEMOS / "character"),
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
                p.set_default_timeout(45000)
                errors = []
                p.on("pageerror", lambda e: errors.append(str(e)))
                p.on(
                    "dialog",
                    lambda d: asyncio.create_task(
                        d.accept("v08spin" if d.type == "prompt" else None)
                    ),
                )
                await p.goto(url)

                async def wait_rev(n):
                    await p.wait_for_function(
                        f'document.querySelector("#rev").textContent==="v{n}" && !document.querySelector("#loading").textContent'
                    )

                char_base = len(json.loads((DEMOS / "character" / "assembly.json").read_text()))
                joint_base = len(json.loads((DEMOS / "joint" / "assembly.json").read_text()))
                # 1. Character project shows timeline, 3 clips, skeleton helper toggle, scrub, and GIF export.
                await wait_rev(char_base)
                await p.wait_for_selector("#timeline:not([hidden])")
                clips = await p.locator("#clipSelect option").all_text_contents()
                assert len(clips) == 3, clips
                await p.select_option("#clipSelect", "wave")
                await p.wait_for_selector("#skelBtn:not([hidden])")
                await p.click("#skelBtn")
                assert "active" in (await p.get_attribute("#skelBtn", "class") or "")
                await p.click("#playBtn")
                await p.locator("#scrub").fill("0.7")
                await p.locator("#scrub").dispatch_event("input")
                t_label = await p.inner_text("#timeLabel")
                assert not t_label.startswith("0.00"), t_label
                await p.wait_for_timeout(400)
                await p.screenshot(path=str(Path(td) / "v08.png"))
                print("PASS timeline, clips, skeleton toggle, scrub")

                async with p.expect_download() as dl_info:
                    await p.click("#exportGif")
                dl = await dl_info.value
                data = (await dl.path()).read_bytes()
                assert data[:4] == b"GIF8", data[:16]
                print(f"PASS GIF export ({len(data)} bytes)")

                # 2. New project: apply spin animation via Inspector and verify timeline appears.
                await p.click("#new")
                await p.wait_for_selector('[data-id="block"]')
                await wait_rev(1)
                assert await p.locator("#timeline").is_hidden()
                await p.click("#applyAnim")
                await wait_rev(2)
                await p.wait_for_selector("#timeline:not([hidden])")
                print("PASS apply spin animation -> timeline visible")

                # 3. Switching back to static joint hides timeline cleanly.
                await p.select_option("#projects", "joint")
                await p.wait_for_selector('[data-id="shade"]')
                await wait_rev(joint_base)
                assert await p.locator("#timeline").is_hidden()
                assert not errors, errors
                await browser.close()
                print("PASS v08_ui_test")
        finally:
            proc.send_signal(2)
            await asyncio.wait_for(proc.wait(), 10)


if __name__ == "__main__":
    asyncio.run(run())
