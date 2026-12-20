"""The browser client in real Chrome, under the production Content-Security-Policy, with scripted model replies.
Skipped when Playwright or Chrome is not available."""
import re
import socket
import tempfile
import threading
import time
from pathlib import Path

import app as webapp
import pytest
import uvicorn
from scripted_model import ScriptedClient
from webutil import PASSWORD, add

from ensa_agent import places, tools
from ensa_agent.agent import EnsaAgent

sync_api = pytest.importorskip("playwright.sync_api")

CASES = {
    "merged": ([[("trace_variable", {"target": "HHHSex"})], [("publish_result", {"result_id": "R1", "title": "How HHHSex was merged"})]],
               "**Merged cleanly.** See `HHHSex`.\n\n- First point\n- Second point\n\n| Check | Result |\n| --- | --- |\n| Mismatches | 0 |"),
    "trend": ([[("get_indicator", {"indicator": "fcs_poor_borderline"})],
               [("publish_result", {"result_id": "R1", "chart": "line", "x": "round", "y": "value", "series": "season", "note": "Hollow: unweighted."})]],
              "Line."),
    "rank": ([[("rank_regions", {"indicator": "fcs_poor_borderline", "round_id": "2025-10"})],
              [("publish_result", {"result_id": "R1", "chart": "bar", "x": "region", "y": "value"})]], "Bars."),
    "relate": ([[("relate_indicators", {"indicator_x": "fcs_poor_borderline", "indicator_y": "rcsi_phase3", "round_id": "2025-10"})],
                [("publish_result", {"result_id": "R1", "chart": "scatter", "x": "fcs_poor_borderline", "y": "rcsi_phase3"})]], "Scatter."),
    "map": ([[("get_indicator", {"indicator": "fcs_poor_borderline", "breakdown": "region"})],
             [("publish_result", {"result_id": "R1", "chart": "heatmap", "x": "round", "y": "group", "series": "value"})]], "Heatmap."),
    "attack": ([], "<img src=x onerror=\"window.INJECTED=1\"> <script>window.INJECTED=1</script> **plain**"),
    "caveat": ([[("compare_rounds", {"indicator": "fcs_poor_borderline", "round_a": "2024-02", "round_b": "2025-10"}),
                 ("list_rounds", {})]], "Down by 987.6 points, not 63.7."),
    # A figure the tools returned, with a small number and a year that are not checked.
    "size": ([[("list_rounds", {})]], "{households:,} households in {round}, 3 regions."),
    # A change written the wrong way, and a count of households written as a percentage.
    "wrongway": ([[("list_rounds", {})]], "It rose from 45.2% to 41.5%. {households}% in {round}."),
    # A definition from a reference document, attributed, with its figures.
    "document": ([[("search_documents", {"query": "FCS thresholds"})]],
                 "According to Invented Food Agency 2021, p. 2, the thresholds are 21 and 35."),
}


# What the model was asked, with the line naming a place picked with "@".
ASKED = []


class Router(EnsaAgent):
    def __init__(self):
        super().__init__(client=ScriptedClient([]))

    def ask(self, question, on_event=None):
        ASKED.append(question)
        # A suggested follow-up names none of the cases: it gets the trend.
        key = next((k for k in CASES if k in question), "trend")
        self.client.script, self.client.answer = CASES[key]
        if key in ("size", "wrongway"):
            self.client.answer = self.client.answer.format(**tools._table("rounds.csv").iloc[0])
        return super().ask(question, on_event)


def serve(must_change=False):
    """A server with its own accounts in a temporary folder, and one account (ana@example.org)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    state = Path(tempfile.mkdtemp(prefix="ensa_browser_"))
    acc = add(webapp.open_accounts(state), must_change=must_change)
    server = uvicorn.Server(uvicorn.Config(webapp.create_app(acc, Router, state), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            return server, f"http://127.0.0.1:{port}"
        time.sleep(0.05)
    raise RuntimeError("server did not start")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome", headless=True)
        except Exception as e:  # no Chrome on this machine
            pytest.skip(f"Chrome not available: {e}")
        yield b
        b.close()


@pytest.fixture
def page(browser):
    server, url = serve()
    context = browser.new_context(accept_downloads=True, viewport={"width": 1280, "height": 900})
    p = context.new_page()
    p.problems, p.outside = [], []
    p.on("pageerror", lambda e: p.problems.append(str(e)))
    p.on("console", lambda m: p.problems.append(m.text) if m.type == "error" else None)
    p.on("request", lambda r: p.outside.append(r.url) if not r.url.startswith((url, "data:", "blob:")) else None)
    p.goto(url)
    sign_in(p)
    p.wait_for_selector("#app:not([hidden])")
    yield p
    context.close()
    server.should_exit = True


def sign_in(p, password=PASSWORD):
    p.wait_for_selector("#lock:not([hidden])")
    p.fill("#email", "ana@example.org")
    p.fill("#password", password)
    p.click("#lock button[type=submit]")


def ask(p, question):
    turns = p.locator(".turn .a").count()
    p.fill("#question", question)
    p.press("#question", "Enter")
    # Not wait_for_function: it polls with eval, which the app's Content-Security-Policy rightly blocks.
    p.locator(".turn .a").nth(turns).wait_for(timeout=15000)
    return p.locator(".turn").last


def test_home_page_shows_examples_and_the_synthetic_label(page):
    assert page.locator(".example").count() == 4
    assert page.locator("#welcome").is_visible()
    if "SYNTHETIC" in (page.locator("#banner").text_content() or ""):
        assert "households" in page.locator("#kicker").text_content()


@pytest.mark.parametrize(("question", "rows"), [("trend", 14), ("rank", None), ("relate", None), ("map", None)])
def test_every_chart_type_draws(page, question, rows):
    turn = ask(page, question)
    turn.locator(".chart svg").first.wait_for(timeout=10000)
    if rows:
        assert turn.locator("table.data tbody tr").count() == rows
    assert not page.problems and not page.outside


def test_answer_text_is_rendered_safely(page):
    turn = ask(page, "attack")
    assert turn.locator(".answer-text img, .answer-text script").count() == 0
    assert "<img" in turn.locator(".answer-text").text_content()
    assert turn.locator(".answer-text strong").text_content() == "plain"
    assert page.evaluate("window.INJECTED") is None


def test_table_filter_sort_and_csv(page):
    turn = ask(page, "merged")
    assert turn.locator(".answer-text table.md").count() == 1 and turn.locator(".answer-text code").text_content() == "HHHSex"
    total = turn.locator("table.data tbody tr").count()
    turn.locator(".table-bar input").fill("2018-10")
    assert turn.locator("table.data tbody tr").count() == 1 < total
    with page.expect_download() as d:
        turn.locator(".table-bar .small").click()
    assert d.value.suggested_filename.endswith(".csv")
    text = Path(d.value.path()).read_text(encoding="utf-8-sig")
    assert text.count("\n") == 1 and "2018-10" in text


def test_sources_list_the_tool_calls(page):
    turn = ask(page, "merged")
    turn.locator(".sources summary").click()
    assert "trace_variable" in turn.locator(".sources").text_content()
    assert page.locator("#tool-count").text_content() == "2"


def test_history_survives_a_reload(page):
    ask(page, "merged")
    assert page.locator(".history li").count() == 1
    page.reload()
    page.wait_for_selector(".history li")
    page.locator(".history li button").first.click()
    # The chat comes from the server: wait for it before counting.
    page.locator(".turn").first.wait_for()
    assert page.locator(".turn").count() == 1
    assert page.evaluate("localStorage.length") == 0


def test_chats_come_back_after_signing_in_again(page):
    ask(page, "merged")
    page.click("#sign-out")
    sign_in(page)
    page.wait_for_selector(".history li")
    page.locator(".history li button").first.click()
    page.locator(".turn").first.wait_for()
    assert page.locator(".turn").count() == 1 and not page.problems


def test_a_chat_can_be_deleted(page):
    ask(page, "merged")
    page.on("dialog", lambda d: d.accept())
    page.locator(".history .delete").first.click()
    page.locator(".history li").first.wait_for(state="detached")
    assert page.locator("#welcome").is_visible()


def test_new_chat_starts_empty(page):
    ask(page, "merged")
    page.click("#new-chat")
    assert page.locator(".turn").count() == 0 and page.locator("#welcome").is_visible()


def test_no_horizontal_scroll_on_a_phone(page):
    page.set_viewport_size({"width": 390, "height": 800})
    ask(page, "trend")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_sign_in_a_temporary_password_and_sign_out(browser):
    server, url = serve(must_change=True)
    context = browser.new_context()
    p = context.new_page()
    p.goto(url)
    sign_in(p, password="wrong-password")
    p.locator("#lock-error:not(:empty)").wait_for()
    assert not p.locator("#app").is_visible()
    sign_in(p)
    p.wait_for_selector("#change:not([hidden])")
    assert p.locator("#change-cancel").is_hidden() and not p.locator("#app").is_visible()
    p.fill("#pw-current", PASSWORD)
    p.fill("#pw-new", "A-much-better-pass-7")
    p.fill("#pw-again", "A-different-pass-8")
    p.click("#change button[type=submit]")
    assert "differ" in p.locator("#change-error").text_content()
    p.fill("#pw-again", "A-much-better-pass-7")
    p.click("#change button[type=submit]")
    p.wait_for_selector("#app:not([hidden])")
    assert "Ana Test" in p.locator("#who").text_content()
    p.click("#sign-out")
    p.wait_for_selector("#lock:not([hidden])")
    assert p.locator(".turn").count() == 0
    context.close()
    server.should_exit = True


def test_the_logo_shows_on_the_sign_in_card_and_in_the_side_bar(browser):
    server, url = serve()
    context = browser.new_context()
    p = context.new_page()
    problems = []
    p.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    p.goto(url)
    p.wait_for_selector("#lock:not([hidden])")
    drawn = "img => img.complete && img.naturalWidth > 0"
    assert p.locator(".lock-logo").evaluate(drawn)
    sign_in(p)
    p.wait_for_selector("#app:not([hidden])")
    logo = p.locator(".brand-logo")
    assert logo.evaluate(drawn) and logo.bounding_box()["width"] == 32
    assert p.locator("aside.side").evaluate("e => getComputedStyle(e).backgroundColor") == "rgb(30, 58, 42)"
    assert not problems  # nothing refused by the Content-Security-Policy
    context.close()
    server.should_exit = True


def test_change_password_from_the_side_bar_can_be_cancelled(page):
    page.click("#change-open")
    page.wait_for_selector("#change:not([hidden])")
    assert page.locator("#change-cancel").is_visible() and "other sessions" in page.locator("#change-why").text_content()
    page.click("#change-cancel")
    page.wait_for_selector("#app:not([hidden])")


def test_caveats_and_unchecked_figures_are_shown_whatever_the_model_wrote(page):
    turn = ask(page, "caveat: was it 63.7?")
    assert turn.locator(".result").count() == 0  # nothing published
    assert "987.6" in turn.locator(".grounding.warn").first.text_content()
    assert "63.7" in turn.locator(".grounding.question").text_content()
    caveats = turn.locator(".caveats li")
    assert any("different seasons" in t for t in caveats.all_text_contents())
    assert any("Unweighted" in t for t in caveats.all_text_contents())
    page.reload()
    page.wait_for_selector(".history li")
    page.locator(".history li button").first.click()
    page.locator(".turn .caveats li").first.wait_for()
    assert page.locator(".turn .caveats li").count() == caveats.count() and page.locator(".turn .grounding.warn").count() == 2
    assert not page.problems


def test_direction_and_unit_mismatches_are_shown(page):
    turn = ask(page, "wrongway")
    households = str(tools._table("rounds.csv")["households"].iloc[0])
    assert "It rose from 45.2% to 41.5%." in turn.locator(".grounding.warn.direction").text_content()
    assert households in turn.locator(".grounding.warn.unit").text_content()
    assert not page.problems


def test_a_published_chart_carries_its_caveats_and_provenance(page):
    turn = ask(page, "trend")
    result = turn.locator(".result")
    assert result.locator(".note").text_content() == "Assistant's note: Hollow: unweighted."
    assert any("Point estimates" in c for c in result.locator(".result-caveats li").all_text_contents())
    prov = result.locator(".provenance").text_content()
    assert prov.startswith("Provenance. Tables: get_indicator(indicator=fcs_poor_borderline") and "fingerprint" in prov
    assert "Assistant: " in turn.locator(".a > .provenance").text_content()
    assert not page.problems


def test_a_checked_answer_says_so(page):
    turn = ask(page, "size")
    ok = turn.locator(".grounding.ok").text_content()
    assert "was found in the tool results" in ok and "(2 not checked: small whole numbers and years)" in ok
    assert turn.locator(".grounding.warn").count() == 0


def test_the_example_opens_from_the_side_bar_without_a_model(page):
    page.locator(".side-nav [data-open=example]").click()
    turn = page.locator(".turn").last
    turn.locator(".chart svg").first.wait_for(timeout=10000)
    assert turn.locator(".example-tag").count() == 1 and turn.locator(".grounding.ok").count() == 1
    assert "Model: none (fixed example)" in turn.locator(".a > .provenance").text_content()
    assert page.locator(".history li").count() == 1 and page.locator("#tool-count").text_content() == "4"
    assert not page.problems and not page.outside


def test_how_it_works_and_rounds_pages(page):
    page.locator(".side-nav [data-open=how]").click()
    page.locator("#info-body h2").wait_for()
    assert page.locator("#info-body h2").text_content() == "How it works" and page.locator("#welcome").is_hidden()
    assert page.locator("#info-body [data-fill=min_households]").text_content() == "30"
    assert page.locator("#info-body [data-fill=questions_per_day_per_user]").text_content() == "50"
    page.locator(".side-nav [data-open=rounds]").click()
    page.locator("#info-body table").wait_for()
    body = page.locator("#info-body").text_content()
    assert page.locator("#info-body tbody tr").count() == 14 and "get_indicator" in body and "crosswalk.csv" in body
    assert "Assistant version" in body and "Fingerprint of the tables" in body and "SYNTHETIC" in body
    page.click("#info-back")
    assert page.locator("#info").is_hidden() and page.locator("#welcome").is_visible()
    assert not page.problems and not page.outside


def test_the_welcome_page_warns_and_links_to_the_example_and_the_pages(page):
    caution = page.locator(".caution").text_content()
    assert "survey estimates" in caution and "not official" in caution and "preliminary" in caution
    assert page.locator(".welcome-links button").count() == 3
    page.locator(".welcome-links [data-open=example]").click()
    turn = page.locator(".turn").last
    turn.locator(".chart svg").first.wait_for(timeout=10000)
    assert turn.locator(".example-tag").count() == 1 and turn.locator(".grounding.ok").count() == 1
    assert not page.problems and not page.outside


def test_feedback_on_an_answer_and_the_usage_line(page):
    assert page.locator("#usage").text_content() == "Questions today: 0 of 50"
    turn = ask(page, "merged")
    turn.locator(".feedback .rate").nth(1).click()
    turn.locator(".feedback textarea").fill("The flag is missing.")
    turn.locator(".feedback .small").click()
    page.locator(".feedback .muted").wait_for()
    assert "saved" in turn.locator(".feedback").text_content()
    assert re.match(r"Questions today: [1-9]\d* of \d+", page.locator("#usage").text_content())
    assert not page.problems


def test_the_documents_cited_and_their_figures_are_shown_apart(page):
    turn = ask(page, "document")
    cited = turn.locator(".documents-cited li a")
    assert cited.count() == 1 and "Invented guide to the food consumption score" in cited.text_content()
    assert cited.get_attribute("href") == "https://example.org/demo/fcs-guide.pdf" and "noopener" in cited.get_attribute("rel")
    assert "p. 2" in cited.text_content()
    assert "From the reference documents, not the data: 21, 35" in turn.locator(".grounding.documents").text_content()
    assert "Documents: index built" in turn.locator(".provenance").last.text_content()
    assert not page.problems and not page.outside


REPORT_CSP = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">"""


def report(page, turn):
    with page.expect_download() as d:
        turn.locator(".answer-actions .report").click()
    return d.value.suggested_filename, Path(d.value.path()).read_text(encoding="utf-8-sig")


def test_the_answer_downloads_as_one_html_file_that_works_offline(page, browser):
    turn = ask(page, "trend")
    turn.locator(".chart svg").first.wait_for(timeout=10000)
    name, html = report(page, turn)
    assert re.fullmatch(r"ensa-answer-\d{4}-\d{2}-\d{2}-1\.html", name)
    assert html.startswith("<!doctype html>") and REPORT_CSP in html and '<meta charset="utf-8">' in html
    assert "<script" not in html and not re.search(r"\son\w+=", html) and "<link" not in html
    assert "SYNTHETIC DEMO DATA" in html and "Point estimates only" in html and "Assistant's note: Hollow: unweighted." in html
    assert "<svg" in html and html.count("<tr>") >= 15  # the chart, and the 14 rows of the table with its head
    assert "Provenance. Tables: get_indicator(indicator=fcs_poor_borderline" in html and "<code>get_indicator</code>" in html
    assert "Check of the figures" in html
    # Opened from disk, it shows without asking for anything and without an error.
    path = Path(tempfile.mkdtemp(prefix="ensa_report_")) / name
    path.write_text(html, encoding="utf-8")
    other = browser.new_context(java_script_enabled=False).new_page()
    requests = []
    other.on("request", lambda r: requests.append(r.url))
    other.goto(path.as_uri())
    assert other.locator("h1").text_content() == "ENSA data assistant: answer" and other.locator(".chart svg").count() == 1
    assert requests == [path.as_uri()]
    other.context.close()
    assert not page.problems and not page.outside


def test_the_report_escapes_the_model_text(page):
    turn = ask(page, "attack")
    _, html = report(page, turn)
    assert "<img" not in html and "&lt;img src=x" in html and "&lt;script&gt;" in html and "<strong>plain</strong>" in html


def test_follow_ups_are_buttons_that_ask_the_question(page):
    turn = ask(page, "trend")
    buttons = turn.locator(".followups .followup")
    assert 2 <= buttons.count() <= 3
    first = buttons.first.text_content()
    assert first.startswith("Show ") and "by region" in first
    buttons.first.click()
    page.locator(".turn .a").nth(1).wait_for(timeout=15000)
    assert page.locator(".turn .q").last.text_content() == first and ASKED[-1] == first
    assert not page.problems


def test_at_opens_the_places_and_the_keyboard_picks_one(page):
    # expect() waits for the list of the last key typed: each key updates it.
    expect = sync_api.expect
    box = page.locator("#question")
    box.press_sequentially("trend in @wad")
    options = page.locator("#place-list li")
    expect(options).to_have_count(1)
    expect(options.first).to_have_text(re.compile("^Wadi Fira"))
    box.press("Enter")
    assert box.input_value() == "trend in Wadi Fira" and page.locator("#place-list").is_hidden()
    assert "Wadi Fira (region)" in page.locator("#place-chip .chip").text_content()
    # Accents are ignored; the arrows move; Escape closes without picking.
    box.press_sequentially(" @ouaddaï")
    expect(options).to_have_count(1)
    expect(options.first).to_have_text(re.compile("^Ouaddai"))
    box.press("Escape")
    assert page.locator("#place-list").is_hidden() and box.input_value().endswith("@ouaddaï")
    box.fill("trend in Wadi Fira ")
    box.press_sequentially("@")
    expect(options).to_have_count(len(places.known()))
    box.press("ArrowDown")
    expect(options.nth(1)).to_have_attribute("aria-selected", "true")
    second = options.nth(1).text_content()
    assert box.get_attribute("aria-activedescendant") == "place-1"
    box.press("ArrowUp")
    box.press("Tab")
    assert page.locator("#place-list").is_hidden() and second not in box.input_value()
    # Sending: the model gets the line naming the place picked last, the chat shows the question as typed.
    box.press("Enter")
    page.locator(".turn .a").first.wait_for(timeout=15000)
    assert ASKED[-1].startswith("[Place selected: Batha (region)]\ntrend in Wadi Fira Batha")
    assert page.locator(".turn .q").first.text_content() == "trend in Wadi Fira Batha"
    assert page.locator(".turn .place-tag").text_content() == "Place selected: Batha (region)"
    assert page.locator("#place-chip").is_hidden()
    assert not page.problems and not page.outside


def test_the_place_chip_can_be_removed(page):
    box = page.locator("#question")
    box.press_sequentially("@la")
    sync_api.expect(page.locator("#place-list li").first).to_have_text(re.compile("^Lac"))
    page.locator("#place-list li").first.click()
    assert box.input_value() == "Lac" and page.locator("#place-chip").is_visible()
    page.locator("#place-chip .chip-remove").click()
    assert page.locator("#place-chip").is_hidden() and box.input_value() == "Lac"
