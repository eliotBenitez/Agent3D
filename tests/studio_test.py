"""Integration with a real MCP client and a headless Chromium. Uses disposable copies."""

import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from playwright.async_api import async_playwright

from agent3d import DEMOS, HERE


async def run():
    with tempfile.TemporaryDirectory() as t:
        folder = Path(t) / "joint"
        shutil.copytree(DEMOS / "joint", folder)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m", "agent3d.studio",
            "--no-browser",
            "--workspace",
            t,
            "--port",
            "0",
            str(folder),
            str(DEMOS / "flange"),
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            url = (await proc.stdout.readline()).decode().strip()
            cfg = StdioServerParameters(
                env={k: os.environ[k] for k in ("BA", "BOB") if k in os.environ},
                command=sys.executable,
                args=["-m", "agent3d.server", str(folder)],
            )
            async with (
                async_playwright() as pw,
                stdio_client(cfg) as streams,
                ClientSession(*streams) as client,
            ):
                await client.initialize()
                browser = await pw.chromium.launch(
                    args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
                )
                p = await browser.new_page(viewport={"width": 1360, "height": 836})
                p.set_default_timeout(12000)
                errors = []
                p.on("pageerror", lambda err: errors.append(str(err)))
                p.on(
                    "response",
                    lambda r: (
                        print(r.status, r.url, flush=True) if r.status >= 400 else None
                    ),
                )
                await p.goto(url)

                async def ready(n):
                    print("Waiting", n, flush=True)
                    await p.wait_for_function(
                        f'document.querySelector("#rev").textContent==="v{n}" && !document.querySelector("#loading").textContent'
                    )

                await ready(2)
                await p.click("#compare")
                await p.wait_for_selector("#labels span:nth-child(2)")
                await p.click("#compare")
                await ready(2)
                await p.click('[data-id="foot"]')
                await p.click("canvas", position={"x": 451, "y": 210})
                assert (
                    await p.locator(".row.active[data-id]").get_attribute("data-id")
                    != "foot"
                )
                await p.click('[data-id="shade"]')
                await (
                    p.locator("label")
                    .filter(has_text="Наклон")
                    .locator("input")
                    .fill("-30")
                )
                await p.click("#save")
                await p.wait_for_selector("#notice.bad")
                assert await p.locator('[data-id="shade"].bad').count()
                await (
                    p.locator("label")
                    .filter(has_text="Наклон")
                    .locator("input")
                    .fill("-85")
                )
                await p.locator("input[type=color]").fill("#379cd1")
                await p.click("#save")
                await ready(3)
                assert (
                    json.loads((folder / "assembly.json").read_text())[-1]["spec"][
                        "objects"
                    ]["shade"]["color"]
                    == "#379cd1"
                )
                async with p.expect_download() as downloaded:
                    await p.click("#download")
                assert (await (await downloaded.value).path()).read_bytes()[
                    :4
                ] == b"glTF"
                await p.click("#verify")
                await p.wait_for_function(
                    'document.querySelector("#notice").textContent==="Проверка пройдена"'
                )
                await p.click("#history button:nth-child(2)")
                await ready(2)
                await p.click("#restore")
                await ready(4)
                assert (
                    json.loads((folder / "assembly.json").read_text())[-1]["spec"][
                        "objects"
                    ]["shade"]["color"]
                    == "#e78536"
                )

                async def agent(n, angle):
                    r = await client.call_tool(
                        "assembly",
                        {"action": "set", "expected": n, "data": {"elbow": angle}},
                    )
                    assert not r.is_error, r.content

                await agent(4, 100)
                await ready(5)
                assert "MCP" in await p.inner_text("#events")
                elbow = p.locator("label").filter(has_text="Локоть").locator("input")
                assert float(await elbow.input_value()) == 100
                await elbow.fill("95")
                await agent(5, 98)
                await p.wait_for_selector("#notice.bad")
                assert await p.is_disabled("#save")
                assert float(await elbow.input_value()) == 95
                p.on(
                    "dialog",
                    lambda dialog: asyncio.create_task(
                        dialog.accept("newscene" if dialog.type == "prompt" else None)
                    ),
                )
                await p.click("#history button:first-child")
                await ready(6)
                await p.fill("#prompt", "Сделай плафон бирюзовым, локоть 80")
                await p.click("#send")
                await p.wait_for_selector("#decision:not([hidden])")
                await p.click("#reject")
                await p.wait_for_selector("#prompt")
                assert len(json.loads((folder / "assembly.json").read_text())) == 6
                await p.fill("#prompt", "Сделай плафон бирюзовым, локоть 80")
                await p.click("#send")
                await p.click("#accept")
                await ready(7)
                updated = json.loads((folder / "assembly.json").read_text())[-1]
                assert updated["spec"]["params"]["elbow"] == 80
                assert updated["spec"]["objects"]["shade"]["color"] == "#18a69b"
                await p.click("#new")
                await ready(1)
                await p.select_option("#add", "sphere")
                await ready(2)
                await p.wait_for_selector('[data-id="sphere1"].active')
                await p.click("#copy")
                await ready(3)
                await p.wait_for_selector('[data-id="copy1"].active')
                await p.click("#remove")
                await ready(4)
                await p.click('[data-id="block"]')
                await p.click("#translate")
                await p.wait_for_timeout(200)
                await p.click("#translate")
                await p.click("#rotate")
                await p.click("#rotate")
                await p.click('button[title="Медь"]')
                await p.click("#save")
                await ready(5)
                await p.select_option("#projects", "flange")
                await ready(2)
                assert not errors, errors
                await browser.close()
                print(
                    "PASS: WebGL selection, comparison, collision rejection, edit, GLB, verify, restore, live MCP, dirty conflict, project switch, proposal, reject, publish, create, add, copy, delete, tools, material"
                )
        finally:
            proc.send_signal(2)
            await asyncio.wait_for(proc.wait(), 10)


if __name__ == "__main__":
    asyncio.run(run())
