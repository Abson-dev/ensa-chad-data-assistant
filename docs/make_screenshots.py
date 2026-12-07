"""The README screenshots, on the invented survey of demo/make_demo_data.py with scripted replies: real figures must
never appear here. No ENSA data, no API key, no agreement file.

    python docs/make_screenshots.py

Needs the packages of requirements-dev.txt (Playwright) and Chrome, Edge or Playwright's Chromium. The figures in the
scripted answers are those the tools return on the invented survey, so the figure check finds them.
"""
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "web", REPO / "tests", REPO / "demo"):
    sys.path.insert(0, str(p))
# A throwaway folder for the accounts, the invented tables and the outputs: nothing here touches this computer's
# accounts or data, and the agreement file is never read.
ROOT = Path(tempfile.mkdtemp(prefix="ensa_screens_"))
for key in ("ENSA_AGENT_PROVIDER", "ENSA_AGENT_MODEL", "ENSA_AGENT_BASE_URL", "ENSA_AGENT_API_KEY_ENV"):
    os.environ.pop(key, None)
# Every reply is scripted, so no key is used. This placeholder only stops the banner from saying that the assistant
# cannot answer next to the answers it shows; it is never sent anywhere.
os.environ["ANTHROPIC_API_KEY"] = "scripted-replies-no-key"
os.environ["ENSA_AGENT_STATE"] = str(ROOT / "state")
os.environ["ENSA_AGREEMENT"] = str(ROOT / "no_agreement.json")

import make_demo_data  # noqa: E402
import make_demo_documents  # noqa: E402

make_demo_data.build(ROOT / "data", keep_inputs=ROOT)
os.environ["ENSA_AGENT_DATA"] = str(ROOT / "data")
os.environ["ENSA_AGENT_DOCS"] = str(make_demo_documents.build(ROOT / "documents" / "collection"))
os.environ["ENSA_AGENT_DOCS_INDEX"] = str(ROOT / "documents" / "documents_index.sqlite")

import app as webapp  # noqa: E402
import uvicorn  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from scripted_model import ScriptedClient  # noqa: E402
from webutil import PASSWORD, add  # noqa: E402

from ensa_agent import documents  # noqa: E402
from ensa_agent.agent import EnsaAgent  # noqa: E402

documents.build(log=lambda _: None)

SYNTHETIC = "**Synthetic demo data: every value here is invented.** "
CASES = {
    "food consumption": (
        [[("get_indicator", {"indicator": "fcs_poor_borderline"})],
         [("publish_result", {"result_id": "R1", "chart": "line", "x": "round", "y": "value", "series": "season",
                              "title": "Poor or borderline food consumption, by season"})]],
        SYNTHETIC + "Comparing October with October, the share was 41.5% in Oct 2025, against 35.7% in Oct 2024 and "
        "21.8% in Oct 2018. The February rounds, in the lean season, are drawn apart. Rounds with no usable weight are "
        "shown hollow; no significance test is available here."),
    "regions": (
        [[("rank_regions", {"indicator": "fcs_poor_borderline", "round_id": "2025-10"})],
         [("publish_result", {"result_id": "R1", "chart": "bar", "x": "region", "y": "value",
                              "title": "Poor or borderline food consumption by region, Oct 2025"})]],
        SYNTHETIC + "In Oct 2025, Lac (54.7%) and Ouaddai (50.3%) had the highest shares, against 41.5% nationally. "
        "Salamat and Tibesti are hidden: too few households, or hidden so that they cannot be worked out from the others."),
    "sex of the household head": (
        [[("trace_variable", {"target": "HHHSex"})],
         [("publish_result", {"result_id": "R1", "title": "How the sex of the household head was merged"})]],
        SYNTHETIC + "The sex of the household head was copied unchanged in every round: from `sexe` up to Feb 2023 and "
        "from `HHHSex` since Oct 2023. The independent Stata check finds no mismatch in any round."),
}


class Router(EnsaAgent):
    def __init__(self):
        super().__init__(client=ScriptedClient([]))

    def ask(self, question, on_event=None):
        key = next(k for k in CASES if k in question)
        self.client.script, self.client.answer = CASES[key]
        return super().ask(question, on_event)


def launch(p):
    for kw in ({"channel": "chrome"}, {"channel": "msedge"}, {}):
        try:
            return p.chromium.launch(headless=True, **kw)
        except Exception:  # this browser is not installed
            continue
    raise SystemExit("No Chrome, Edge or Chromium for Playwright.")


def shoot(page, path):
    turn = page.locator(".turn").last
    turn.locator("table.data").first.wait_for(timeout=15000)
    if turn.locator(".chart").count():
        turn.locator(".chart svg").first.wait_for(timeout=15000)
    page.wait_for_timeout(600)
    turn.evaluate("e => e.scrollIntoView()")
    # A long answer pushes its chart below the fold: scroll just enough to show the whole chart.
    chart, ask = turn.locator(".chart").first, page.locator("#question").bounding_box()
    box = chart.bounding_box() if turn.locator(".chart").count() else None
    if box and box["y"] + box["height"] > ask["y"] - 24:
        page.mouse.move(ask["x"] + ask["width"] / 2, ask["y"] - 200)
        page.mouse.wheel(0, box["y"] + box["height"] - ask["y"] + 48)
        page.wait_for_timeout(400)
    page.mouse.move(0, 0)
    page.screenshot(path=path)


def main():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    acc = add(webapp.open_accounts(ROOT / "state"), email="demo@example.org", name="Demo User")
    server = uvicorn.Server(uvicorn.Config(webapp.create_app(acc, Router, ROOT / "state"), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    out = REPO / "docs" / "screenshots"
    out.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as p:
            browser = launch(p)
            page = browser.new_context(viewport={"width": 1320, "height": 900}, device_scale_factor=2).new_page()
            page.goto(f"http://127.0.0.1:{port}")
            page.wait_for_selector("#lock:not([hidden])")
            page.fill("#email", "demo@example.org")
            page.fill("#password", PASSWORD)
            page.click("#lock button[type=submit]")
            page.locator("#examples .example").first.wait_for()
            page.mouse.move(0, 0)
            page.screenshot(path=out / "home.png")
            page.locator(".welcome-links [data-open=example]").click()
            shoot(page, out / "example.png")
            for name, question in [("trend-chart", "How has poor or borderline food consumption changed, comparing October with October?"),
                                   ("region-ranking", "Which regions had the most poor or borderline consumption in Oct 2025?"),
                                   ("merge-trace", "How was the sex of the household head merged across the rounds? Is any value wrong?")]:
                page.click("#new-chat")
                page.fill("#question", question)
                page.press("#question", "Enter")
                shoot(page, out / f"{name}.png")
            browser.close()
    finally:
        server.should_exit = True
        time.sleep(0.3)
        shutil.rmtree(ROOT, ignore_errors=True)
    print(f"Screenshots written to {out}")


if __name__ == "__main__":
    main()
