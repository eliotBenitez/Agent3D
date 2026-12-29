"""Integration test for the Agent3D Review Viewer with a live MCP client."""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from playwright.async_api import async_playwright

from agent3d import DEMOS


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
                bad_responses = []
                p.on("pageerror", lambda err: errors.append(str(err)))
                p.on(
                    "response",
                    lambda r: bad_responses.append((r.status, r.url)) if r.status >= 400 else None,
                )
                await p.goto(url)

                async def ready(n):
                    await p.wait_for_function(
                        f'document.querySelector("#rev").textContent==="v{n}" && !document.querySelector("#loading").textContent'
                    )

                await ready(2)

                # Compare revisions
                await p.click("#compare")
                await p.wait_for_selector("#labels span:nth-child(2)")
                await p.click("#compare")
                await ready(2)

                # Select object in tree, verify read-only details, pick another object on canvas
                await p.click('[data-id="foot"]')
                props_text = await p.inner_text("#props")
                assert "foot" in props_text, props_text
                await p.click("canvas", position={"x": 451, "y": 210})
                assert (
                    await p.locator(".row.active[data-id]").get_attribute("data-id")
                    != "foot"
                )

                # Verify current revision GLB
                await p.click("#verify")
                await p.wait_for_function(
                    'document.querySelector("#notice").textContent==="Проверка пройдена"'
                )

                # Copy camera pose for agent
                await p.click("#copyCam")
                await p.wait_for_function(
                    'document.querySelector("#notice").textContent.startsWith("Камера скопирована")'
                )
                cam = await p.evaluate("() => window.__agent3dLastCopiedCamera")
                assert cam and "at" in cam and "look" in cam, cam

                # Copy selected object + camera context for agent
                selected_id = await p.locator(".row.active[data-id]").get_attribute("data-id")
                await p.click("#copyContext")
                await p.wait_for_function(
                    'document.querySelector("#notice").textContent.startsWith("Контекст скопирован")'
                )
                ctx_payload = await p.evaluate("() => window.__agent3dLastCopiedContext")
                assert ctx_payload["project"] == "joint", ctx_payload
                assert ctx_payload["revision"] == 2, ctx_payload
                assert ctx_payload["selected"]["id"] == selected_id, ctx_payload
                assert ctx_payload["selected"]["bounds"] is not None, ctx_payload
                assert "at" in ctx_payload["camera"] and "look" in ctx_payload["camera"], ctx_payload

                # Universal diagnostic layer selector & render button on any solid scene
                assert await p.is_visible("#diagLayer") and await p.is_enabled("#diagLayer")
                assert await p.is_visible("#diagBtn") and await p.is_enabled("#diagBtn")
                await p.select_option("#diagLayer", "albedo")
                await p.click("#diagBtn")
                await p.wait_for_function(
                    'document.querySelector("#light").open && document.querySelector("#full").complete && document.querySelector("#full").naturalWidth > 0',
                    timeout=60000,
                )
                assert "Слой albedo готов" in await p.inner_text("#notice")
                await p.click("#closeLight")

                # Live MCP patch should auto-refresh viewer via polling
                r = await client.call_tool(
                    "assembly",
                    {
                        "action": "patch",
                        "expected": 2,
                        "data": {"shade": {"color": "#379cd1"}},
                    },
                )
                assert not r.is_error, r.content
                await ready(3)
                assert (
                    json.loads((folder / "assembly.json").read_text())[-1]["spec"][
                        "objects"
                    ]["shade"]["color"]
                    == "#379cd1"
                )

                # Roll back to v2 via viewer history & restore
                await p.click("#history button:nth-child(2)")
                await ready(2)
                await p.click("#restore")
                await ready(4)
                history = json.loads((folder / "assembly.json").read_text())
                assert len(history) == 4
                assert history[-1]["spec"]["objects"]["shade"]["color"] == "#e78536"

                # Export GLB
                dl_href = await p.get_attribute("#download", "href")
                with urllib.request.urlopen(url.rstrip("/") + dl_href) as resp:
                    assert resp.status == 200
                    assert resp.read()[:4] == b"glTF"

                # Mutating editor endpoint must be rejected
                req = urllib.request.Request(
                    url.rstrip("/") + "/api/joint/edit",
                    data=json.dumps(
                        {"action": "patch", "expected": 4, "data": {"shade": {"color": "#111111"}}}
                    ).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "X-Agent3D": "studio",
                    },
                    method="POST",
                )
                try:
                    urllib.request.urlopen(req)
                    raise AssertionError("Expected HTTP 400 for removed patch action")
                except urllib.error.HTTPError as exc:
                    assert exc.code == 400, exc.code
                    body = json.loads(exc.read())
                    assert body.get("error") == "Unknown action", body

                # Switch project
                await p.select_option("#projects", "flange")
                await ready(2)

                assert not errors, errors
                assert not bad_responses, bad_responses
                await browser.close()
                print(
                    "PASS: Review Viewer (compare, pick, details, verify, copyCam, live MCP refresh, restore, GLB export, editor action rejected, project switch)"
                )
        finally:
            proc.send_signal(2)
            await asyncio.wait_for(proc.wait(), 10)


if __name__ == "__main__":
    asyncio.run(run())
