"""The parts of the web app taken from the WFP Chad assistant: the fixed example, the information pages and the
feedback."""
import json

import app as webapp
import pytest
from webutil import client, scripted, signed_in, sse, store

from ensa_agent import tools


def test_the_example_needs_no_model_and_every_figure_is_found(tmp_path):
    def no_model():
        raise AssertionError("the example must not create an agent")

    c = signed_in(tmp_path, no_model)
    r = c.post("/api/example").json()
    e = r["turn"]
    assert e["example"] and e["question"] and e["text"].startswith("A fixed example")
    assert e["grounding"]["checked"] >= 6 and e["grounding"]["ok"], e["grounding"]
    chart = e["published"]["chart"]
    assert chart["type"] == "line" and chart["x"] == "round" and chart["series"] == "season"
    assert [t["tool"] for t in e["tool_calls"]] == ["get_indicator", "compare_rounds", "compare_rounds", "publish_result"]
    # Each change is between two rounds of the same season.
    compared = [t["args"] for t in e["tool_calls"] if t["tool"] == "compare_rounds"]
    assert all(a["round_a"][-2:] == a["round_b"][-2:] for a in compared)
    assert e["provenance"]["model"].startswith("none") and e["published"]["provenance"]["data"]["fingerprint"]
    assert "not official results" in e["text"] and "do not explain" in e["text"] and "Synthetic demo data" in e["text"]
    assert any(c.startswith("Unweighted") for c in e["caveats"])
    # Kept as a chat of the account, titled as an example.
    assert c.get("/api/chats").json()[0]["title"].startswith("Example: ")
    assert c.get(f"/api/chats/{r['chat_id']}").json()["turns"][0]["example"]


def test_the_example_does_not_count_against_the_daily_limit(tmp_path):
    c = signed_in(tmp_path)
    c.post("/api/example")
    assert c.get("/api/status").json()["usage"]["today"] == 0


def test_the_example_is_not_sent_to_the_model_as_history(tmp_path):
    seen = []

    def factory():
        agent = scripted()()
        seen.append(agent)
        return agent

    c = signed_in(tmp_path, factory)
    chat_id = c.post("/api/example").json()["chat_id"]
    events = sse(c.post("/api/chat/stream", json={"question": "and in Lac?", "chat_id": chat_id}))
    assert events[-1]["type"] == "answer" and events[-1]["chat_id"] == chat_id
    assert [m["content"] for m in seen[-1].client.calls[0]["messages"]] == ["and in Lac?"]


def test_the_example_needs_an_account(tmp_path):
    assert client(store(tmp_path), tmp_path).post("/api/example").status_code == 401


def test_about_gives_the_data_the_rounds_the_tables_and_the_tools(tmp_path):
    a = signed_in(tmp_path).get("/api/about").json()
    assert a["data"]["synthetic"] and a["data"]["fingerprint"] and a["data"]["rounds"] == len(a["rounds"]) == 14
    assert {"round_id", "round", "season", "households", "weighted"} <= set(a["rounds"][0])
    assert {"indicators.csv", "crosswalk.csv", "stata_*.csv", "data_issues.csv"} <= {t["name"] for t in a["tables"]}
    assert {t["name"] for t in a["tools"]} == {t.name for t in tools.TOOLS} and all(t["does"].endswith(".") for t in a["tools"])
    assert a["limits"]["questions_per_day_per_user"] > 0 and a["limits"]["small_cells"]["min_households"] == 30
    assert a["agent"]["version"] and a["agent"]["commit"]


def test_about_needs_an_account(tmp_path):
    assert client(store(tmp_path), tmp_path).get("/api/about").status_code == 401


def test_about_holds_names_not_values(tmp_path):
    """The pages give names, dates and counts of rounds and households, never an indicator value."""
    text = signed_in(tmp_path).get("/api/about").text
    values = tools._indicators()["value"].dropna()
    assert not any(f"{v:.1f}" in text for v in values if v not in {round(v)} and v > 13)


def test_the_first_sentence_of_a_tool():
    assert webapp.first_sentence("Rules (e.g. why a variable\n\nis missing). More here.") == "Rules (e.g. why a variable is missing)."
    assert webapp.first_sentence("No full stop") == "No full stop."


def test_feedback_is_kept_with_the_turn_and_on_this_computer(tmp_path):
    c = signed_in(tmp_path, scripted([[("list_rounds", {})]], "Fourteen rounds."))
    chat_id = sse(c.post("/api/chat/stream", json={"question": "rounds?"}))[-1]["chat_id"]
    r = c.post("/api/feedback", json={"chat_id": chat_id, "turn": 0, "rating": "down", "comment": "Missing the seasons."})
    assert r.json() == {"ok": True}
    rows = [json.loads(x) for x in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()]
    # The question and answer come from the server's copy, not from the browser.
    assert rows[0]["rating"] == "down" and rows[0]["question"] == "rounds?" and rows[0]["answer"] == "Fourteen rounds."
    assert rows[0]["user"] == "ana@example.org" and rows[0]["tool_calls"][0]["tool"] == "list_rounds" and rows[0]["caveats"]
    assert c.get(f"/api/chats/{chat_id}").json()["turns"][0]["feedback"] == "down"


@pytest.mark.parametrize("body", [{"turn": 0, "rating": "maybe"}, {"turn": 0, "rating": "up", "comment": "x" * 1001},
                                  {"turn": 5, "rating": "up"}])
def test_feedback_refuses_a_bad_rating_a_long_comment_or_a_missing_turn(tmp_path, body):
    c = signed_in(tmp_path)
    chat_id = sse(c.post("/api/chat/stream", json={"question": "q"}))[-1]["chat_id"]
    assert c.post("/api/feedback", json={"chat_id": chat_id, **body}).status_code in (400, 404, 422)
    assert not (tmp_path / "feedback.jsonl").exists()
