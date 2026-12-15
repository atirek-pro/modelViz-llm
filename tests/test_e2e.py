"""Real-browser tests (Playwright + Chromium). Run with:  pytest -m e2e
Needs a running server: MODEL_VIZ_E2E_URL (default http://127.0.0.1:8765) and a model it can open."""

import os

import pytest

pytestmark = pytest.mark.e2e
URL = os.environ.get("MODEL_VIZ_E2E_URL", "http://127.0.0.1:8765")
MODEL = os.environ.get("MODEL_VIZ_E2E_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
TABS = ["graph", "flow", "params", "act", "steer", "tune", "compare", "merge"]


def test_every_tab_renders_without_errors():
    sync_api = pytest.importorskip("playwright.sync_api")
    errors = []
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1500, "height": 950})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(f"{URL}/?source={MODEL}")
        page.wait_for_selector("#tree .tree-row", timeout=120000)
        for tab in TABS:
            page.click(f'.tab-btn[data-tab="{tab}"]')
            page.wait_for_timeout(1500)
            assert page.locator(f"#tab-{tab}").is_visible()
        page.click("#open-disk")
        page.wait_for_selector(".fb-row", timeout=20000)
        page.keyboard.press("Escape")
        b.close()
    assert errors == []
