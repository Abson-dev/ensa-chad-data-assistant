"""The follow-up questions: built by the server from the tool calls and their tables, in the language of the question,
only questions the tools can answer, none after a refusal or a call that returned no table."""
import re
from types import SimpleNamespace as NS

import pytest
from scripted_model import ScriptedClient, usage

from ensa_agent import followups, tools
from ensa_agent.agent import EnsaAgent

FCS = "Poor or borderline food consumption (28/42)"
# Nothing that asks for a cause, a forecast, a recommendation or a hidden value.
BANNED = re.compile(r"why|cause|forecast|predict|recommend|should|hidden|suppress|estimate|pourquoi|prévi|recommand|masqu|caché",
                    re.IGNORECASE)


def suggested(question, *calls):
    tools.begin_question()
    for name, args in calls:
        getattr(tools, name).call(args)
    got = followups.build(question, list(tools.TRACE))
    assert len(got) == len(set(got)) <= followups.MAX
    assert not any(BANNED.search(q) for q in got), got
    return got


def test_after_a_national_trend_the_same_by_region_and_by_sex():
    got = suggested("How has poor or borderline food consumption changed?", ("get_indicator", {"indicator": "fcs_poor_borderline"}))
    assert got[0] == f'Show "{FCS}" by region across the rounds.'
    assert any("by sex of the household head" in q for q in got)
    assert any(q.startswith(f'Which regions had the highest "{FCS}" in ') for q in got)


def test_after_a_regional_ranking_the_trend_in_the_top_region():
    got = suggested("Which regions rank highest on rCSI phase 3 in Oct 2025?",
                    ("rank_regions", {"indicator": "rcsi_phase3", "round_id": "2025-10"}))
    top = tools.RESULTS["R1"]["rows"].iloc[0]["region"]
    assert got[0] == f'How did "{tools._name("rcsi_phase3")}" change in {top} across the rounds?'


def test_after_two_rounds_compared_the_same_by_sex_of_the_head_and_by_region():
    got = suggested("Compare Oct 2024 and Oct 2025",
                    ("compare_rounds", {"indicator": "fcs_poor_borderline", "round_a": "2024-10", "round_b": "Oct 2025"}))
    assert got[:2] == [f'Compare "{FCS}" between Oct 2024 and Oct 2025 by sex of the household head.',
                       f'Compare "{FCS}" between Oct 2024 and Oct 2025 by region.']


def test_a_breakdown_without_values_is_not_suggested(monkeypatch):
    monkeypatch.setattr(followups, "_has", lambda ind, breakdown, rounds=None: breakdown != "head_sex")
    got = suggested("Compare", ("compare_rounds", {"indicator": "fcs_poor_borderline", "round_a": "2024-10", "round_b": "2025-10"}))
    assert got and not any("sex" in q for q in got)


def test_after_a_document_search_a_related_data_question():
    got = suggested("What are the FCS thresholds?", ("search_documents", {"query": "FCS thresholds"}))
    assert got == [f'How did "{FCS}" change nationally across the rounds?', f'Show "{FCS}" by region across the rounds.']
    assert suggested("History of the surveys?", ("list_documents", {})) == [followups.TEMPLATES["en"]["indicators"]]


def test_after_a_trace_the_documented_issues_of_the_variable():
    got = suggested("How was HHHSex merged?", ("trace_variable", {"target": "HHHSex"}))
    assert got[0] == "Which data issues were documented for HHHSex?"


def test_in_the_language_of_the_question():
    got = suggested("Comment a évolué la consommation alimentaire pauvre ou limite ?",
                    ("get_indicator", {"indicator": "fcs_poor_borderline"}))
    assert got[0] == f"Montre « {FCS} » par région, sur l'ensemble des passages."
    # The line naming a place picked in the web app does not make a French question English.
    assert followups.language("[Place selected: Lac (region)]\nQuelles régions ont les taux les plus élevés ?") == "fr"
    assert followups.language("Which regions have the highest rates?") == "en"


@pytest.mark.parametrize("call", [("get_indicator", {"indicator": "no_such_indicator"}),
                                  ("rank_regions", {"indicator": "fcs_poor_borderline", "round_id": "1999-10"}),
                                  ("list_rounds", {})])
def test_a_call_with_no_table_to_follow_suggests_nothing(call):
    assert suggested("x", call) == []


def test_the_agent_returns_them_but_not_after_a_refusal_or_a_limit():
    a = EnsaAgent(client=ScriptedClient([[("get_indicator", {"indicator": "fcs_poor_borderline"})]], "Done.")).ask("trend?")
    assert a.followups and a.followups[0].startswith("Show ")
    client = ScriptedClient([])
    client.replies = [NS(content=[], stop_reason="refusal", usage=usage())]
    assert EnsaAgent(client=client).ask("x").followups == []
    looping = ScriptedClient([[("get_indicator", {"indicator": "fcs_poor_borderline"})]] * 5)
    assert EnsaAgent(client=looping, max_iterations=2).ask("trend?").followups == []
