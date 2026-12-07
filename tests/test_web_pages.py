"""The parts of the web app taken from the WFP Chad assistant: the fixed example and the information pages."""
import app as webapp
from webutil import client, signed_in, store

from ensa_agent import tools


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
