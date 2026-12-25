import re
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    b = pw.chromium.launch(
        args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
    )
    p = b.new_page(viewport={"width": 1450, "height": 930})
    p.set_default_timeout(39000)
    p.on("pageerror", lambda e: print("error", e, flush=True))
    p.on("dialog", lambda d: d.accept())
    p.goto("http://127.0.0.1:8796/")
    p.wait_for_selector("#tree .row", timeout=6000)
    p.select_option("#projects", "lamp")
    p.wait_for_selector('[data-id="cap"]')
    p.click("#settings")
    p.click("#sample")
    p.wait_for_selector("#thumb")
    p.click("#done")
    p.click("#send")
    p.wait_for_selector("#stop")
    p.click("#stop")
    p.wait_for_function(
        'document.querySelector("#notice").innerText.includes("остановлена")'
    )
    print("cancelled", flush=True)
    p.click("#send")
    p.wait_for_selector("#decision:not([hidden])")
    p.wait_for_timeout(800)
    values = [
        float(x)
        for x in re.findall(r"Совпадение силуэта ([0-9.]+)%", p.inner_text("#events"))
    ][::-1]
    assert len(values) == 3 and values[-1] > 93 and values[-1] > values[0], values
    assert p.locator("#strip button").count() >= 3
    print(p.inner_text("#events"), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        p.screenshot(path=str(Path(tmp) / "vision.png"))
    p.click("#strip button:last-child")
    p.click("#closeLight")
    p.click("#reject")
    p.wait_for_function(
        "document.querySelector('#rev').textContent==='v2' && !document.querySelector('#prompt').disabled"
    )
    print("PASS reject")
    b.close()
