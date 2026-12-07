"""The parts of the web app taken from the WFP Chad assistant: the fixed example."""
from webutil import client, signed_in, store


def test_the_example_needs_no_model_and_every_figure_is_found(tmp_path):
    def no_model():
        raise AssertionError("the example must not create an agent")

    c = signed_in(tmp_path, no_model)
    e = c.post("/api/example").json()["turn"]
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


def test_the_example_does_not_count_against_the_daily_limit(tmp_path):
    c = signed_in(tmp_path)
    c.post("/api/example")
    assert c.get("/api/status").json()["usage"]["today"] == 0


def test_the_example_needs_an_account(tmp_path):
    assert client(store(tmp_path), tmp_path).post("/api/example").status_code == 401
