"""What the reader sees (checked by the server) and the agent loop with a scripted model."""
import json

import pandas as pd
import pytest
from scripted_model import ScriptedClient

from ensa_agent import results, tools
from ensa_agent.agent import SYSTEM, EnsaAgent


def national(rows):
    return rows(tools.get_indicator, indicator="fcs_poor_borderline")[1].split()[1]


# ---- Publishing ---------------------------------------------------------------------------------------------

def test_publish_a_line_by_season(rows):
    rid = national(rows)
    assert tools.publish_result.call({"result_id": rid, "chart": "line", "x": "round", "y": "value", "series": "season"}).startswith("Published")
    p = tools.PUBLISHED[0]
    assert p["chart"]["x_order"][0] == "Oct 2018" and p["row_count"] == 14 and p["source"]["tool"] == "get_indicator"
    assert "NaN" not in json.dumps(p)  # the browser receives nulls


def test_publish_refuses_joining_seasons(rows):
    assert "must not join" in tools.publish_result.call({"result_id": national(rows), "chart": "line", "x": "round", "y": "value"})
    assert not tools.PUBLISHED


@pytest.mark.parametrize(("kw", "why"), [
    ({"chart": "pie"}, "Chart must be"),
    ({"chart": "bar", "x": "nope", "y": "value"}, "No column"),
    ({"chart": "bar", "x": "", "y": "value"}, "column is required"),
    ({"chart": "scatter", "x": "round", "y": "value"}, "two numeric"),
    ({"chart": "heatmap", "x": "round", "y": "group", "series": "round"}, "numeric series"),
])
def test_publish_refuses_a_chart_the_data_cannot_support(rows, kw, why):
    assert why in tools.publish_result.call({"result_id": national(rows), **kw})


def test_publish_refuses_duplicate_rows_on_a_chart(rows):
    rid = rows(tools.get_indicator, indicator="fcs_poor", breakdown="region")[1].split()[1]
    assert "More than one row" in tools.publish_result.call({"result_id": rid, "chart": "bar", "x": "round", "y": "value"})
    assert "Too many series" not in tools.publish_result.call({"result_id": rid, "chart": "heatmap", "x": "round", "y": "group", "series": "value"})


def test_publish_unknown_result():
    assert "Unknown result_id" in tools.publish_result.call({"result_id": "R99"})


def test_publish_too_many_rows():
    stored = {"id": "R1", "rows": pd.DataFrame({"a": range(tools.LIMITS["max_rows_shown"] + 1)}), "title": "t", "tool": "x", "args": {}}
    with pytest.raises(results.PublishError):
        results.build_publication(stored, "table", "", "", "", "", "", [], tools.LIMITS)


def test_results_never_carry_household_columns(rows):
    for tool, kw in [(tools.trace_variable, {"target": "admin1"}), (tools.get_merge_status, {}), (tools.search_variables, {"term": "sexe"})]:
        t, _ = rows(tool, **kw)
        assert not set(t.columns) & {"hh_id", "uuid", "weight", "weight_norm", "admin2", "admin3"}


# ---- The loop ----------------------------------------------------------------------------------------------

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


def test_loop_shows_nothing_when_several_tables_are_unpublished():
    assert scripted([[("list_rounds", {})], [("get_merge_status", {})]]).ask("?").published is None


def test_a_new_question_forgets_earlier_results():
    agent = scripted([[("get_merge_status", {})]])
    agent.ask("one")
    agent.client.script = []
    assert agent.ask("two").published is None


def test_follow_up_keeps_only_question_and_answer():
    agent = scripted([], "First answer.")
    agent.ask("first")
    agent.ask("second")
    assert [m["content"] for m in agent.client.calls[-1]["messages"]] == ["first", "First answer.", "second"]


def test_the_request_uses_the_limits_and_the_cached_prompt():
    agent = scripted([])
    agent.ask("q")
    kw = agent.client.calls[0]
    assert agent.max_iterations == tools.LIMITS["max_tool_rounds"]
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert {t["name"] for t in kw["tools"]} == {t.name for t in tools.TOOLS}
    assert kw["output_config"] == {"effort": "high"} and kw["fallbacks"] == "default" and kw["max_tokens"] == 16000


def test_a_refusal_is_reported():
    client = ScriptedClient([])
    from scripted_model import NS, usage

    client.replies = [NS(content=[], stop_reason="refusal", usage=usage())]
    a = EnsaAgent(client=client).ask("q")
    assert a.refused and "declined" in a.text


def test_running_out_of_rounds_says_so():
    client = ScriptedClient([])

    client.script = [[("list_rounds", {})]] * (tools.LIMITS["max_tool_rounds"] + 3)
    agent = EnsaAgent(client=client)
    assert "limit for one question" in agent.ask("q").text
    assert len(client.calls) == tools.LIMITS["max_tool_rounds"]  # at most max_tool_rounds model calls


def test_tool_events_reach_the_listener():
    seen = []
    scripted([[("list_rounds", {})]]).ask("rounds", on_event=seen.append)
    assert seen and seen[0]["type"] == "tool" and seen[0]["tool"] == "list_rounds"


def test_the_instructions_name_every_merge_tool_and_cover_the_cautions():
    for name in ("trace_variable", "get_recode_table", "get_merge_status", "suggest_mapping", "publish_result"):
        assert name in SYSTEM
    for caution in ("Never estimate", "significant", "unweighted", "February"):
        assert caution in SYSTEM


def test_the_whole_request_is_cached_and_thinking_blocks_are_bound():
    """The tool loop's earlier rounds are read from the cache, and a thinking block the API cannot match to the
    conversation (one the fallback model wrote) is dropped instead of failing the request."""
    agent = scripted([])
    agent.ask("q")
    kw = agent.client.calls[0]
    assert kw["cache_control"] == {"type": "ephemeral"}
    assert kw["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    assert kw["betas"] == ["server-side-fallback-2026-07-01", "thinking-binding-controls-2026-08-01"]
