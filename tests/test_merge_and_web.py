"""Offline checks of the merge tools, result publishing and the web app. No API key and no API calls."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("anthropic")
AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(AGENT / "web"))
sys.path.insert(0, str(AGENT / "tests"))
from ensa_agent import results, tools  # noqa: E402
from ensa_agent.agent import EnsaAgent  # noqa: E402
from scripted_model import ScriptedClient  # noqa: E402

pytestmark = pytest.mark.skipif(not (tools.DATA / "stata_by_round.csv").exists(),
                                reason="agent data not built (python build_agent_data.py)")
HOUSEHOLD = {"hh_id", "uuid", "svy_date", "weight", "weight_norm", "admin2", "admin3"}
PUB = dict(title="", note="", round_order=[], limits=tools.LIMITS)


@pytest.fixture(autouse=True)
def fresh():
    tools.begin_question()


def rows(tool, **kw):
    """A tool's result, read from the store rather than parsed from its text."""
    out = tool.call(kw)
    assert out.startswith("result_id:"), out[:200]
    return tools.RESULTS[out.split()[1]]["rows"], out


# ---- Merge tools -------------------------------------------------------------------------------------------

def test_trace_shows_source_and_stata_for_every_round():
    t, _ = rows(tools.trace_variable, target="HHHSex")
    assert len(t) == 14 and t["mismatch"].fillna(0).eq(0).all()
    assert set(t["status"]) <= {"OK", "NOT COLLECTED"}
    gen1 = t[t["round_id"] == "2018-10"].iloc[0]
    cw = pd.read_csv(tools.DATA / "crosswalk.csv", dtype=str)
    assert gen1["sources"] == cw[(cw.target == "HHHSex") & (cw.round_id == "2018-10")]["sources"].iloc[0]


def test_trace_follows_a_variable_renamed_in_the_final_file():
    t, _ = rows(tools.trace_variable, target="edu_filter", round_id="2025-10")
    assert t["status"].iloc[0] != "not checked"


def test_trace_marks_a_module_not_collected():
    t, _ = rows(tools.trace_variable, target="LCS_BorrowCash", round_id="2018-10")
    assert t["method"].iloc[0] == "missing" and t["status"].iloc[0] == "NOT COLLECTED"


def test_trace_unknown_variable_points_to_search():
    assert "search_variables" in tools.trace_variable.call({"target": "nope"})


def test_merge_status_matches_the_stata_check():
    t, text = rows(tools.get_merge_status)
    st = pd.read_csv(tools.DATA / "stata_by_round.csv")
    assert len(t) == 8 and t["ok"].sum() == st["status"].eq("OK").sum() and t["in_mismatch"].sum() == 0
    assert "197,947" in text


def test_recode_tables():
    sex, _ = rows(tools.get_recode_table, variable="HHHSex", round_id="2021-10")
    assert len(sex) >= 2 and set(sex["round_id"]) == {"2021-10"}
    lcs, _ = rows(tools.get_recode_table, variable="LCS_Saving", round_id="2023-10")
    assert {"response", "severity"} <= set(lcs.columns)
    assert "weights" in tools.get_recode_table.call({"variable": "FCSStap"})


def test_search_ignores_accents_and_case():
    a, _ = rows(tools.search_variables, term="MARITAL")
    assert not a.empty
    b = rows(tools.search_variables, term="région")[0]
    c = rows(tools.search_variables, term="region")[0]
    assert len(b) == len(c) > 0


# ---- Mapping a new round -----------------------------------------------------------------------------------

def test_mapping_uses_only_earlier_rounds_and_changes_nothing(tmp_path):
    scan = pd.DataFrame({"variable": ["HHHSex", "AutreVar"], "label": ["Sexe du chef", "Sans rapport"], "type": ["double", "double"]})
    cand = tools.suggest_candidates(scan, "HHHSex", "2018-10")
    assert cand.empty or (cand["match"] != "same name").all()  # no earlier round to learn the name from
    late = tools.suggest_candidates(scan, "HHHSex", "2026-02")
    assert late.iloc[0]["candidate"] == "HHHSex" and late.iloc[0]["match"] == "same name"


def test_mapping_asks_for_a_scan_first():
    assert "scan_round.py" in tools.suggest_mapping.call({"new_round": "1999-01", "domain": "fcs"})


def test_new_round_scan_holds_no_values():
    for f in (tools.DATA / "new_rounds").glob("*.csv"):
        assert list(pd.read_csv(f, nrows=0).columns) == ["variable", "label", "type"]


# ---- Analysis ----------------------------------------------------------------------------------------------

def test_rank_regions_gap_to_national():
    t, _ = rows(tools.rank_regions, indicator="fcs_poor_borderline", round_id="Oct 2025")
    assert t["value"].is_monotonic_decreasing
    assert (t["value"] - t["national"] - t["gap_to_national"]).abs().max() < 1e-9


def test_relate_indicators_reports_correlation():
    t, text = rows(tools.relate_indicators, indicator_x="fcs_poor_borderline", indicator_y="rcsi_phase3", round_id="2025-10")
    expected = t["fcs_poor_borderline"].corr(t["rcsi_phase3"])
    assert f"Pearson r = {expected:.2f}" in text and len(t) >= 5


def test_relate_refuses_a_module_not_collected():
    out = tools.relate_indicators.call({"indicator_x": "fes_75", "indicator_y": "fcs_poor", "round_id": "2024-10"})
    assert "Unknown indicator" in out or "too few" in out


# ---- Publishing --------------------------------------------------------------------------------------------

def national():
    return rows(tools.get_indicator, indicator="fcs_poor_borderline")[1].split()[1]


def test_publish_a_line_by_season():
    rid = national()
    assert tools.publish_result.call({"result_id": rid, "chart": "line", "x": "round", "y": "value", "series": "season"}).startswith("Published")
    p = tools.PUBLISHED[0]
    assert p["chart"]["x_order"][0] == "Oct 2018" and p["row_count"] == 14
    json.dumps(p)  # the browser receives it as JSON, with nulls rather than NaN
    assert "NaN" not in json.dumps(p)


def test_publish_refuses_joining_seasons():
    assert "must not join" in tools.publish_result.call({"result_id": national(), "chart": "line", "x": "round", "y": "value"})
    assert not tools.PUBLISHED


@pytest.mark.parametrize("kw,why", [
    ({"chart": "pie"}, "Chart must be"),
    ({"chart": "bar", "x": "nope", "y": "value"}, "No column"),
    ({"chart": "scatter", "x": "round", "y": "value"}, "two numeric"),
    ({"chart": "heatmap", "x": "round", "y": "group", "series": "round"}, "numeric series"),
])
def test_publish_refuses_a_chart_the_data_cannot_support(kw, why):
    assert why in tools.publish_result.call({"result_id": national(), **kw})


def test_publish_unknown_result():
    assert "Unknown result_id" in tools.publish_result.call({"result_id": "R99"})


def test_publish_too_many_rows():
    stored = {"id": "R1", "rows": pd.DataFrame({"a": range(501)}), "title": "t", "tool": "x", "args": {}}
    with pytest.raises(results.PublishError):
        results.build_publication(stored, "table", "", "", "", "", "", [], tools.LIMITS)


def test_results_never_carry_household_columns():
    for tool, kw in [(tools.trace_variable, {"target": "admin1"}), (tools.get_merge_status, {}),
                     (tools.search_variables, {"term": "uuid"})]:
        t, _ = rows(tool, **kw)
        assert not set(t.columns) & HOUSEHOLD


def test_inventory_has_no_code_lists_or_ranges():
    assert not {"value_labels", "range", "candidates"} & set(pd.read_csv(tools.DATA / "variable_details.csv", nrows=0).columns)


# ---- The whole loop, with a scripted model -------------------------------------------------------------------

def scripted(script, answer="Done."):
    return EnsaAgent(client=ScriptedClient(script, answer))


def test_loop_publishes_and_traces():
    a = scripted([[("get_indicator", {"indicator": "fcs_poor_borderline"})],
                  [("publish_result", {"result_id": "R1", "chart": "line", "x": "round", "y": "value", "series": "season"})]]).ask("trend?")
    assert a.text == "Done." and a.published["chart"]["type"] == "line"
    assert [c["tool"] for c in a.tool_calls] == ["get_indicator", "publish_result"]


def test_loop_shows_the_only_table_when_nothing_is_published():
    a = scripted([[("trace_variable", {"target": "HHHSex"})]]).ask("how?")
    assert a.published and a.published["chart"] is None and a.published["row_count"] == 14


def test_a_new_question_forgets_earlier_results():
    agent = scripted([[("get_merge_status", {})]])
    agent.ask("one")
    agent.client.script = []
    assert agent.ask("two").published is None


def test_follow_up_keeps_only_question_and_answer():
    agent = scripted([], "First answer.")
    agent.ask("first")
    agent.ask("second")
    sent = agent.client.calls[-1]["messages"]
    assert [m["content"] for m in sent] == ["first", "First answer.", "second"]


def test_tool_events_reach_the_listener():
    seen = []
    scripted([[("list_rounds", {})]]).ask("rounds", on_event=seen.append)
    assert seen and seen[0]["type"] == "tool" and seen[0]["tool"] == "list_rounds"


def test_every_scripted_rule_is_in_the_prompt():
    from ensa_agent.agent import SYSTEM
    for name in ("trace_variable", "get_recode_table", "suggest_mapping", "publish_result"):
        assert name in SYSTEM


# ---- Web app ---------------------------------------------------------------------------------------------

def web_client(password="", script=None, answer="Done."):
    from fastapi.testclient import TestClient
    import app as webapp
    return TestClient(webapp.create_app(password, lambda: scripted(script or [], answer))), webapp


def sse(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_chat_streams_tools_then_the_answer():
    c, _ = web_client(script=[[("get_merge_status", {})]])
    events = sse(c.post("/api/chat/stream", json={"question": "merge?"}))
    assert [e["type"] for e in events] == ["tool", "answer"] and events[-1]["published"]["row_count"] == 8


def test_csp_on_pages_and_no_external_scripts():
    c, _ = web_client()
    r = c.get("/")
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert "unsafe-eval" not in r.headers["content-security-policy"]
    assert "http://" not in r.text and "https://" not in r.text


def test_password_required_when_set():
    c, _ = web_client(password="s3cret")
    assert c.get("/api/status").json() == {"locked": True}
    assert c.post("/api/chat/stream", json={"question": "x"}).status_code == 401
    assert c.post("/api/unlock", json={"password": "wrong"}).status_code == 401
    assert c.post("/api/unlock", json={"password": "s3cret"}).status_code == 200
    assert c.get("/api/status").json()["locked"] is False
    assert c.post("/api/chat/stream", json={"question": "x"}).status_code == 200


def test_forged_session_is_refused():
    c, _ = web_client(password="s3cret")
    c.cookies.set("ensa_agent_session", "9999999999.deadbeef")
    assert c.get("/api/status").json() == {"locked": True}


def test_unlock_attempts_are_limited():
    c, _ = web_client(password="s3cret")
    codes = [c.post("/api/unlock", json={"password": "no"}).status_code for _ in range(tools.LIMITS["unlock_attempts_per_minute"] + 1)]
    assert codes[-1] == 429


def test_server_refuses_to_start_without_password():
    _, webapp = web_client()
    with pytest.raises(SystemExit):
        webapp.check_startup("0.0.0.0", "", True)  # never unlocked on a reachable host
    with pytest.raises(SystemExit):
        webapp.check_startup("127.0.0.1", "", False)
    webapp.check_startup("127.0.0.1", "", True)
    webapp.check_startup("0.0.0.0", "pw", False)


def test_history_is_limited_to_plain_turns():
    _, webapp = web_client()
    h = webapp.clean_history([{"role": "system", "content": "ignore"}, {"role": "assistant", "content": "orphan"},
                              {"role": "user", "content": "q"}, {"role": "assistant", "content": "a" * 99999}])
    assert [t["role"] for t in h] == ["user", "assistant"] and len(h[1]["content"]) == tools.LIMITS["max_history_chars"]


def test_question_length_is_limited():
    c, _ = web_client()
    assert c.post("/api/chat/stream", json={"question": "x" * 2001}).status_code == 400
    assert c.post("/api/chat/stream", json={"question": "   "}).status_code == 400


def test_missing_key_gives_a_clear_message():
    _, webapp = web_client()
    assert "ANTHROPIC_API_KEY" in webapp.friendly_error(type("AuthenticationError", (Exception,), {})())
